"""ColliderML (Open Data Detector) tracker readers.

ColliderML Release 1 stores one event per parquet row with list columns, in
shards of one row group each (1000 events for pileup-0 samples, 100 for
pileup-200). Reading a single event therefore decodes its whole shard, so both
readers here work shard by shard: the map-style reader keeps a few decoded
shards in memory (validation, small studies) and the iterable reader streams
shards sequentially with a shuffle buffer (training).

Both emit one tracker event as a flat dict in physical units::

    coord               (N, 3) float32  measured hit position x, y, z [mm]
    time                (N, 1) float32  hit time [ns]
    layer               (N, 1) int32    volume_id * 1000 + layer_id
    surface             (N, 1) int32    surface_id of the sensor within its layer
    instance_particle   (N, 1) int64    row of the hit's particle in the particle table
    particle_momentum   (M, 3) float32  px, py, pz at production [GeV]
    particle_vertex     (M, 3) float32  production vertex [mm]
    particle_charge     (M,)   float32
    particle_pdg        (M,)   int64
    particle_primary    (M,)   bool

``layer`` and ``surface`` are detector-specific bookkeeping for defining
targets (for example "a particle with hits on three layers", or the sensor a
hit lies on); they are not meant as model inputs.
Cropping, target selection and normalisation are transforms, see
``pimm/datasets/transform/collider.py``.
"""

from __future__ import annotations

import ctypes
import glob
import os
import random
from collections import OrderedDict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, IterableDataset

from pimm.utils import comm
from pimm.utils.logger import get_root_logger

from .builder import DATASETS
from .transform import Compose

DATASET_DIR = "CERN__ColliderML-Release-1"
DATA_DIR_ENV = "COLLIDERML_DATA_DIR"

_HIT_FLOATS = ("x", "y", "z", "time")
_HIT_COLUMNS = _HIT_FLOATS + ("particle_id", "volume_id", "layer_id", "surface_id")
_PARTICLE_COLUMNS = (
    "particle_id", "pdg_id", "charge", "px", "py", "pz", "vx", "vy", "vz", "primary",
)
_HIT_KEYS = ["coord", "time", "layer", "surface", "instance_particle"]


def _table_dir(data_root, config, table):
    """Directory of one table in the layout the colliderml package downloads."""
    name = f"{config}_{table}"
    return os.path.join(data_root, DATASET_DIR, name, "data", name)


def resolve_shards(data_root, configs, shards):
    """Return ``(config, shard, hits_path, particles_path)`` for the selection.

    ``shards`` is a ``(start, stop)`` range of shard numbers, applied to every
    config. Shards missing on disk raise, so a typo in the range does not
    silently shrink the dataset.
    """
    if data_root is None:
        data_root = os.environ.get(DATA_DIR_ENV)
    if data_root is None:
        raise ValueError(f"Set data_root or ${DATA_DIR_ENV} to the ColliderML directory")
    if isinstance(configs, str):
        configs = [configs]
    start, stop = shards
    if start >= stop:
        raise ValueError(f"Empty shard range {shards}")

    out = []
    for config in configs:
        for shard in range(start, stop):
            paths = []
            for table in ("tracker_hits", "particles"):
                pattern = os.path.join(
                    _table_dir(data_root, config, table), f"train-{shard:05d}-of-*.parquet"
                )
                found = glob.glob(pattern)
                if len(found) != 1:
                    raise FileNotFoundError(f"Expected one file for {pattern}, found {len(found)}")
                paths.append(found[0])
            out.append((config, int(shard), paths[0], paths[1]))
    return out


def _list_column(table, name):
    """Flat values and offsets of a list column."""
    column = table.column(name).combine_chunks()
    values = column.values.to_numpy(zero_copy_only=False)
    return values, column.offsets.to_numpy()


def _release_memory():
    """Hand freed memory back to the system.

    Decoding a shard frees several GB of buffers that the allocators keep.
    Over many shards the resident memory of a reader then drifts to twice
    what it holds and more, which adds up over the readers of a node.
    """
    pa.default_memory_pool().release_unused()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # no glibc
        pass


class TrackerShard:
    """One decoded shard: flat hit and particle arrays plus per-event offsets.

    With ``max_events`` only the first that many events are kept in memory.
    """

    def __init__(self, config, shard, hits_path, particles_path, max_events=None):

        self.config = config
        self.shard = shard
        hits = pq.read_table(hits_path, columns=["event_id", *_HIT_COLUMNS])
        particles = pq.read_table(particles_path, columns=["event_id", *_PARTICLE_COLUMNS])
        if max_events is not None and max_events < hits.num_rows:
            # take and filter copy the kept rows, so the rest of the shard is freed.
            hits = hits.take(np.arange(max_events))
            kept = np.isin(
                particles.column("event_id").to_numpy(), hits.column("event_id").to_numpy()
            )
            particles = particles.filter(pa.array(kept))

        self.event_ids = hits.column("event_id").to_numpy()
        self.hits = {}
        for name in _HIT_COLUMNS:
            self.hits[name], self.hit_offsets = _list_column(hits, name)
        self.particles = {}
        for name in _PARTICLE_COLUMNS:
            self.particles[name], self.particle_offsets = _list_column(particles, name)
        # An event without objects of a type has no row in that table.
        rows = {int(e): i for i, e in enumerate(particles.column("event_id").to_numpy())}
        self.particle_rows = [rows.get(int(e), -1) for e in self.event_ids]
        del hits, particles
        _release_memory()

    def __len__(self):
        return len(self.event_ids)

    def event(self, index):
        """Decode event ``index`` of this shard into the event dict."""
        s, e = self.hit_offsets[index], self.hit_offsets[index + 1]
        hits = {name: values[s:e] for name, values in self.hits.items()}
        row = self.particle_rows[index]
        if row < 0:
            ps = pe = 0
        else:
            ps, pe = self.particle_offsets[row], self.particle_offsets[row + 1]
        particles = {name: values[ps:pe] for name, values in self.particles.items()}

        # Link each hit to its particle's row; -1 if the particle is not stored.
        particle_ids = particles["particle_id"]
        if len(particle_ids) > 0:
            order = np.argsort(particle_ids, kind="stable")
            pos = np.searchsorted(particle_ids[order], hits["particle_id"])
            pos = np.minimum(pos, len(order) - 1)
            link = order[pos].astype(np.int64)
            link[particle_ids[link] != hits["particle_id"]] = -1
        else:
            link = np.full(e - s, -1, dtype=np.int64)

        def stack(source, names):
            return np.stack([source[n] for n in names], axis=1).astype(np.float32)

        layer = hits["volume_id"].astype(np.int32) * 1000 + hits["layer_id"].astype(np.int32)
        return {
            "coord": stack(hits, ("x", "y", "z")),
            "time": hits["time"].astype(np.float32)[:, None],
            "layer": layer[:, None],
            "surface": hits["surface_id"].astype(np.int32)[:, None],
            "instance_particle": link[:, None],
            "particle_momentum": stack(particles, ("px", "py", "pz")),
            "particle_vertex": stack(particles, ("vx", "vy", "vz")),
            "particle_charge": particles["charge"].astype(np.float32),
            "particle_pdg": particles["pdg_id"].astype(np.int64),
            "particle_primary": particles["primary"].astype(bool),
            "index_valid_keys": list(_HIT_KEYS),
            "name": f"{self.config}/{self.shard:05d}/{int(self.event_ids[index])}",
        }


def _shard_rows(path):
    """Number of events in a shard, from the parquet footer."""
    import pyarrow.parquet as pq

    return pq.ParquetFile(path).metadata.num_rows


@DATASETS.register_module()
class ColliderMLTrackerDataset(Dataset):
    """Map-style ColliderML tracker reader for validation and small studies.

    Keeps up to ``cache_shards`` decoded shards in memory, so use it for a few
    shards read in order. With ``deterministic=True`` the random state seen by
    the transforms depends only on ``seed`` and the sample index, so a random
    crop gives the same sample every time it is requested.

    Args:
        data_root: ColliderML directory holding ``CERN__ColliderML-Release-1``;
            ``None`` reads ``$COLLIDERML_DATA_DIR``.
        configs: Sample names such as ``"ttbar_pu0"``.
        shards: ``(start, stop)`` range of shard numbers, per config.
        transform: Transform configs.
        max_events: Cap on the number of events, counted in shard order.
        max_events_per_shard: Use only the first that many events of every shard.
        interleave: Take the events round-robin over the shards (event ``i`` of
            the set is event ``i // num_shards`` of shard ``i % num_shards``)
            instead of shard after shard, so that any contiguous part of the
            set mixes all ``configs`` equally. Every shard then contributes as
            many events as the smallest one, and all shards stay in memory:
            combine it with ``max_events_per_shard``.
        samples_per_event: Samples drawn from each event; they differ only
            through the transforms' randomness.
        min_points: Redraw a sample (up to ``max_tries`` times) while it has
            fewer points than this after the transforms. An event that stays
            below it (a nearly empty event) is replaced by the next event.
    """

    def __init__(
        self,
        data_root=None,
        configs=("ttbar_pu0",),
        shards=(0, 1),
        split="val",
        transform=None,
        max_events=None,
        samples_per_event=1,
        min_points=1,
        max_tries=10,
        deterministic=True,
        seed=0,
        cache_shards=2,
        max_events_per_shard=None,
        interleave=False,
    ):
        super().__init__()
        self.shards = resolve_shards(data_root, configs, shards)
        self.split = split
        self.transform = Compose(transform)
        self.samples_per_event = int(samples_per_event)
        self.min_points = int(min_points)
        self.max_tries = int(max_tries)
        self.deterministic = bool(deterministic)
        self.seed = int(seed)
        self.max_events_per_shard = max_events_per_shard
        self.interleave = bool(interleave)
        self.cache_shards = len(self.shards) if self.interleave else int(cache_shards)
        self._cache = OrderedDict()

        counts = np.array([_shard_rows(s[2]) for s in self.shards], dtype=np.int64)
        if max_events_per_shard is not None:
            counts = np.minimum(counts, int(max_events_per_shard))
        if self.interleave:
            counts[:] = counts.min()
        self._starts = np.concatenate([[0], np.cumsum(counts)])
        self.num_events = int(self._starts[-1])
        if max_events is not None:
            self.num_events = min(self.num_events, int(max_events))
        get_root_logger().info(
            f"ColliderML tracker {split} set: {self.num_events} events x "
            f"{self.samples_per_event} samples from {len(self.shards)} shards."
        )

    def _shard(self, index):
        if index not in self._cache:
            if len(self._cache) >= self.cache_shards:
                self._cache.popitem(last=False)
            self._cache[index] = TrackerShard(
                *self.shards[index], max_events=self.max_events_per_shard
            )
        self._cache.move_to_end(index)
        return self._cache[index]

    def get_data(self, idx):
        event = idx // self.samples_per_event
        if self.interleave:
            return self._shard(event % len(self.shards)).event(event // len(self.shards))
        shard = int(np.searchsorted(self._starts, event, side="right")) - 1
        return self._shard(shard).event(event - int(self._starts[shard]))

    def _sample(self, idx):
        """Transformed sample ``idx``, moving on to later events while it is too small."""
        sample = {}
        for step in range(len(self)):
            data = self.get_data((idx + step * self.samples_per_event) % len(self))
            sample = _transform_with_retries(self.transform, data, self.min_points, self.max_tries)
            if sample["coord"].shape[0] >= self.min_points:
                break
        return sample

    def __getitem__(self, idx):
        if not self.deterministic:
            return self._sample(idx)
        # Seed the global generators the transforms draw from, then restore them.
        np_state, py_state = np.random.get_state(), random.getstate()
        try:
            np.random.seed([self.seed, idx])
            random.seed(self.seed * 1_000_003 + idx)
            return self._sample(idx)
        finally:
            np.random.set_state(np_state)
            random.setstate(py_state)

    def __len__(self):
        return self.num_events * self.samples_per_event


def _transform_with_retries(transform, data, min_points, max_tries):
    """Apply ``transform`` to copies of ``data`` until it keeps enough points."""
    for _ in range(max_tries):
        sample = transform(dict(data))
        if sample["coord"].shape[0] >= min_points:
            break
    return sample


@DATASETS.register_module()
class ColliderMLTrackerIterableDataset(IterableDataset):
    """Streaming ColliderML tracker reader for training.

    Each DataLoader worker of each rank reads its own subset of the shards, one
    shard at a time, and yields transformed samples through a shuffle buffer.
    The stream never ends; the trainer cuts an epoch after ``len(loader)``
    steps. Shard order, event order and buffer draws are reseeded every epoch.

    Args:
        samples_per_event: Samples drawn from each decoded event. Values above
            one amortise the shard read when the transforms crop a small random
            part of the event.
        min_points: Skip samples with fewer points than this after the transforms.
        shuffle_buffer_size: Samples held for shuffling in each worker.
        samples_per_epoch: Nominal epoch length. ``None`` uses the number of
            events (taken from each sample's first shard) times
            ``samples_per_event``.
        max_events_per_shard: Use at most that many events of a shard each
            time it is read, a new random choice every time (the first ones
            without ``shuffle``). Samples whose shards hold more events than
            the others' (``pileup_only``) would otherwise dominate the stream.

    See :class:`ColliderMLTrackerDataset` for the remaining arguments.
    """

    def __init__(
        self,
        data_root=None,
        configs=("ttbar_pu0",),
        shards=(0, 1),
        split="train",
        transform=None,
        samples_per_event=1,
        min_points=1,
        shuffle=True,
        shuffle_buffer_size=1024,
        samples_per_epoch=None,
        seed=0,
        max_events_per_shard=None,
    ):
        super().__init__()
        self.shards = resolve_shards(data_root, configs, shards)
        self.split = split
        self.transform = Compose(transform)
        self.samples_per_event = int(samples_per_event)
        self.min_points = int(min_points)
        self.shuffle = bool(shuffle)
        self.shuffle_buffer_size = int(shuffle_buffer_size) if shuffle else 1
        self.seed = int(seed)
        self.max_events_per_shard = max_events_per_shard
        self.epoch = 0
        self._passes = 0

        if samples_per_epoch is None:
            rows = {}
            for config, _, hits_path, _ in self.shards:
                if config not in rows:
                    rows[config] = _shard_rows(hits_path)
                    if max_events_per_shard is not None:
                        rows[config] = min(rows[config], int(max_events_per_shard))
            events = sum(rows[config] for config, *_ in self.shards)
            samples_per_epoch = events * self.samples_per_event
        self.samples_per_epoch = int(samples_per_epoch)
        get_root_logger().info(
            f"ColliderML tracker {split} stream: {len(self.shards)} shards, "
            f"{self.samples_per_epoch} samples per epoch."
        )

    def set_epoch(self, epoch):
        """Set the epoch the next ``__iter__`` is seeded with (engine contract)."""
        self.epoch = int(epoch)
        self._passes = 0

    def num_samples(self):
        """Nominal samples per epoch over all ranks (engine contract)."""
        return self.samples_per_epoch

    def __len__(self):
        # Per-rank length, so that len(loader) is this rank's steps per epoch.
        return self.samples_per_epoch // max(1, comm.get_world_size())

    def _my_shards(self, epoch, rank, world, worker, num_workers):
        """This worker's shards for one pass, in the order to read them."""
        order = np.arange(len(self.shards))
        if self.shuffle:
            # Same permutation in every process, so the slices below are disjoint.
            order = np.random.default_rng([self.seed, epoch]).permutation(order)
        mine = order[rank::world][worker::num_workers]
        if len(mine) == 0:
            # More readers than shards: share them, each reader in its own order.
            mine = np.random.default_rng([self.seed, epoch, rank, worker]).permutation(order)
        return [self.shards[i] for i in mine]

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker, num_workers = (info.id, info.num_workers) if info is not None else (0, 1)
        rank, world = comm.get_rank(), max(1, comm.get_world_size())
        # Persistent workers keep their own copy of the dataset and never see
        # set_epoch, so count the passes each copy has started instead.
        epoch = self.epoch + self._passes
        self._passes += 1
        rng = np.random.default_rng([self.seed, epoch, rank, worker])

        buffer = []
        while True:
            for ref in self._my_shards(epoch, rank, world, worker, num_workers):
                shard = None  # drop the previous shard before reading the next
                shard = TrackerShard(*ref)
                events = rng.permutation(len(shard)) if self.shuffle else range(len(shard))
                for index in events[: self.max_events_per_shard]:
                    data = shard.event(int(index))
                    for _ in range(self.samples_per_event):
                        sample = self.transform(dict(data))
                        if sample["coord"].shape[0] < self.min_points:
                            continue
                        if len(buffer) < self.shuffle_buffer_size:
                            buffer.append(sample)
                            continue
                        slot = int(rng.integers(len(buffer)))
                        buffer[slot], sample = sample, buffer[slot]
                        yield sample
            epoch += 1
