import logging
import math
from types import SimpleNamespace
from typing import Any, TypeVar, cast

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pa = pytest.importorskip("pyarrow")

import pyarrow.parquet as pq

from pimm.datasets import build_dataset, collate_fn
from pimm.datasets.colliderml import (
    DATASET_DIR,
    ColliderMLTrackerDataset,
    ColliderMLTrackerIterableDataset,
)
from pimm.datasets.transform.collider import PairedNoise, ParticleSpecies, PhiWedgeCrop
from pimm.engines.metrics.hit_sets import FEATURE_NAMES
from pimm.engines.hooks.eval.probes.panoptic import PanopticProbeEvaluator
from pimm.engines.hooks.eval.probes.setflow import SetFlowEvaluator
from pimm.models import build_model
from pimm.models.setflow.setflow_v1m1 import (
    ABSENT,
    CONTEXT,
    MASK,
    RECON,
    SIM,
    TARGET,
    TASKS,
    UNCOND,
    SetFlow,
)

DatasetT = TypeVar("DatasetT", ColliderMLTrackerDataset, ColliderMLTrackerIterableDataset)

WIDTH = math.pi / 2
TRANSFORM = [
    {"type": "PhiWedgeCrop", "width": WIDTH, "min_layers": 2, "min_pt": 0.5},
    {"type": "ParticleTrackParams"},
    {"type": "ToTensor"},
    {
        "type": "Collect",
        "keys": ("coord", "particle", "instance_particle"),
        "offset_keys_dict": {"offset": "coord", "particle_offset": "particle"},
        "feat_keys": ("coord",),
    },
]


def _write_shard(root, config, shard, num_events, rng):
    """Write a tracker_hits and a particles shard in the ColliderML layout."""
    hits = {
        k: []
        for k in ("x", "y", "z", "time", "particle_id", "volume_id", "layer_id", "surface_id")
    }
    parts = {
        k: []
        for k in ("particle_id", "pdg_id", "charge", "px", "py", "pz", "vx", "vy", "vz", "primary")
    }
    for _ in range(num_events):
        num_particles = 6
        ids = rng.permutation(1000)[:num_particles].astype(np.uint64)
        phi = rng.uniform(-np.pi, np.pi, num_particles)
        pt = rng.uniform(0.6, 5.0, num_particles)
        parts["particle_id"].append(ids)
        parts["pdg_id"].append(np.full(num_particles, 211, dtype=np.int64))
        parts["charge"].append(rng.choice([-1.0, 1.0], num_particles).astype(np.float32))
        parts["px"].append((pt * np.cos(phi)).astype(np.float32))
        parts["py"].append((pt * np.sin(phi)).astype(np.float32))
        parts["pz"].append(rng.normal(size=num_particles).astype(np.float32))
        for key in ("vx", "vy", "vz"):
            parts[key].append(rng.normal(size=num_particles).astype(np.float32))
        parts["primary"].append(np.ones(num_particles, dtype=bool))
        # Straight tracks: one hit on each of five layers.
        radius = np.tile(np.arange(1, 6) * 100.0, num_particles)
        owner = np.repeat(np.arange(num_particles), 5)
        hits["x"].append((radius * np.cos(phi[owner])).astype(np.float32))
        hits["y"].append((radius * np.sin(phi[owner])).astype(np.float32))
        hits["z"].append(rng.normal(size=len(owner)).astype(np.float32))
        hits["time"].append(np.zeros(len(owner), dtype=np.float32))
        hits["particle_id"].append(ids[owner])
        hits["volume_id"].append(np.full(len(owner), 16, dtype=np.uint8))
        hits["layer_id"].append(np.tile(np.arange(1, 6) * 2, num_particles).astype(np.uint16))
        hits["surface_id"].append(np.ones(len(owner), dtype=np.uint32))

    for table, columns in (("tracker_hits", hits), ("particles", parts)):
        name = f"{config}_{table}"
        directory = root / DATASET_DIR / name / "data" / name
        directory.mkdir(parents=True, exist_ok=True)
        data = {"event_id": pa.array(np.arange(num_events, dtype=np.uint32))}
        data.update({key: pa.array(list(value)) for key, value in columns.items()})
        pq.write_table(pa.table(data), directory / f"train-{shard:05d}-of-01000.parquet")


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("colliderml")
    rng = np.random.default_rng(0)
    for shard in range(2):
        _write_shard(root, "toy_pu0", shard, num_events=8, rng=rng)
    return str(root)


def _dataset(data_root: str, kind: type[DatasetT], **kwargs: Any) -> DatasetT:
    """Build a ``kind`` reader over the toy data through the registry."""
    cfg = {"type": kind.__name__, "data_root": data_root, "configs": ("toy_pu0",)}
    dataset = build_dataset({**cfg, "transform": TRANSFORM, **kwargs})
    assert isinstance(dataset, kind)
    return dataset


def test_wedge_crop_selects_hits_and_particles(data_root):
    dataset = _dataset(data_root, ColliderMLTrackerDataset, shards=(0, 1))
    event = dataset.get_data(0)
    assert event["coord"].shape == (30, 3)
    assert (event["instance_particle"] >= 0).all()

    center = 0.3
    out = PhiWedgeCrop(width=WIDTH, phi_center=center, min_layers=2, min_pt=0.5)(dict(event))
    phi = np.arctan2(event["particle_momentum"][:, 1], event["particle_momentum"][:, 0])
    inside = np.abs((phi - center + np.pi) % (2 * np.pi) - np.pi) < WIDTH / 2
    # Straight tracks: a particle is in the wedge exactly when all five of its hits are.
    assert len(out["particle_charge"]) == inside.sum()
    assert len(out["coord"]) == 5 * inside.sum()
    # Rotated frame: hits and momenta of kept particles point along the wedge axis.
    assert np.abs(np.arctan2(out["coord"][:, 1], out["coord"][:, 0])).max() < WIDTH / 2
    owner = out["instance_particle"][:, 0]
    assert owner.min() >= 0 and owner.max() == inside.sum() - 1
    hit_phi = np.arctan2(out["coord"][:, 1], out["coord"][:, 0])
    momentum = out["particle_momentum"][owner]
    np.testing.assert_allclose(hit_phi, np.arctan2(momentum[:, 1], momentum[:, 0]), atol=1e-4)


def test_map_dataset_is_deterministic_and_collates(data_root):
    dataset = _dataset(data_root, ColliderMLTrackerDataset, shards=(0, 2), min_points=5)
    assert len(dataset) == 16
    first, again = dataset[9], dataset[9]
    assert torch.equal(first["feat"], again["feat"])
    assert first["feat"].shape[0] >= 5

    batch = collate_fn([dataset[i] for i in range(4)])
    assert isinstance(batch, dict)
    assert batch["offset"][-1] == batch["feat"].shape[0]
    assert batch["particle_offset"][-1] == batch["particle"].shape[0]
    assert batch["particle"].shape[1] == 6


def test_map_dataset_replaces_events_that_stay_too_small(data_root):
    # 10 hits need two of an event's six tracks in the wedge: about every other draw.
    kwargs = {"shards": (0, 2), "min_points": 10, "max_tries": 1}
    dataset = _dataset(data_root, ColliderMLTrackerDataset, **kwargs)
    sizes = [dataset[i]["feat"].shape[0] for i in range(len(dataset))]
    assert min(sizes) >= 10
    assert torch.equal(dataset[3]["feat"], dataset[3]["feat"])
    # The first draws alone leave some samples short.
    assert min(len(dataset.transform(dataset.get_data(i))["feat"]) for i in range(16)) < 10


def test_stream_repeats_and_reshuffles(data_root):
    stream = _dataset(
        data_root, ColliderMLTrackerIterableDataset, shards=(0, 2), min_points=5,
        shuffle_buffer_size=4,
    )
    assert len(stream) == 16

    def take(n):
        np.random.seed(0)  # the wedge centres come from the global generator
        iterator = iter(stream)
        return [next(iterator)["feat"] for _ in range(n)]

    stream.set_epoch(0)
    first = take(40)  # more than one pass over the 16 events: the stream repeats
    stream.set_epoch(0)
    assert all(torch.equal(a, b) for a, b in zip(first, take(40)))
    # A persistent worker's copy is never told the epoch, yet must reshuffle.
    assert not all(torch.equal(a, b) for a, b in zip(first, take(40)))


def test_shard_cap_keeps_the_leading_events_and_interleaves_shards(data_root):
    full = _dataset(data_root, ColliderMLTrackerDataset, shards=(0, 2))
    capped = _dataset(
        data_root, ColliderMLTrackerDataset, shards=(0, 2), max_events_per_shard=3,
        interleave=True,
    )
    assert len(full) == 16 and len(capped) == 6
    for index in range(len(capped)):
        shard, event = index % 2, index // 2
        got, expected = capped.get_data(index), full.get_data(8 * shard + event)
        assert got["name"] == expected["name"] == f"toy_pu0/{shard:05d}/{event}"
        # The cut shard still links every hit to its own particle.
        for key in ("coord", "instance_particle", "particle_momentum", "particle_pdg"):
            np.testing.assert_array_equal(got[key], expected[key])

    in_order = _dataset(
        data_root, ColliderMLTrackerDataset, shards=(0, 2), max_events_per_shard=3
    )
    assert [in_order.get_data(i)["name"][-7:] for i in range(6)] == [
        "00000/0", "00000/1", "00000/2", "00001/0", "00001/1", "00001/2",
    ]  # fmt: skip


def test_stream_uses_a_capped_number_of_events_per_shard_read(data_root):
    def names(shuffle, count):
        stream = ColliderMLTrackerIterableDataset(
            data_root, ("toy_pu0",), shards=(0, 2), max_events_per_shard=3,
            shuffle=shuffle, seed=0,
        )
        assert len(stream) == 6
        iterator = iter(stream)
        return [next(iterator)["name"] for _ in range(count)]

    # Without shuffling: the first three events of each shard, pass after pass.
    one_pass = [f"toy_pu0/{shard:05d}/{event}" for shard in range(2) for event in range(3)]
    assert names(False, 12) == 2 * one_pass
    # With shuffling every read draws its own three events, so more than six turn up.
    assert len(set(names(True, 60))) > 6


def test_particle_species_labels_the_particles():
    data = {
        "particle": np.zeros((5, 6), dtype=np.float32),
        "particle_pdg": np.array([211, -11, 2212, -321, 1000010020]),
    }
    out = ParticleSpecies(pdg_codes=(11, 13, 211, 321, 2212))(data)
    # Classes e, mu, pi, K, p, other; antiparticles share the class.
    np.testing.assert_array_equal(out["particle_species"], [2, 0, 4, 3, 5])
    assert out["particle_species"].dtype == np.int64 and out["particle"].shape == (5, 6)
    empty = ParticleSpecies()({"particle_pdg": np.zeros(0, dtype=np.int64)})
    assert empty["particle_species"].shape == (0,)


def _toy_batch(sizes=((7, 2), (12, 0), (5, 3)), seed=0):
    generator = torch.Generator().manual_seed(seed)
    hits = [torch.randn(n, 3, generator=generator) for n, _ in sizes]
    particles = [torch.randn(p, 6, generator=generator) for _, p in sizes]
    return {
        "feat": torch.cat(hits),
        "offset": torch.tensor([n for n, _ in sizes]).cumsum(0),
        "particle": torch.cat(particles),
        "particle_offset": torch.tensor([p for _, p in sizes]).cumsum(0),
    }


def _toy_model(**kwargs: Any) -> SetFlow:
    torch.manual_seed(0)
    model = build_model(
        {"type": "SetFlow-v1m1", "embed_dim": 32, "depth": 2, "num_heads": 2, "num_bands": 4}
        | kwargs
    )
    assert isinstance(model, SetFlow)
    # The heads start at zero; give them weights so outputs depend on the inputs.
    for head in (model.hit_head, model.particle_head):
        torch.nn.init.normal_(head[-1].weight, std=0.1)
    return model


def test_hit_rank_orders_each_role_of_each_sample():
    model = _toy_model(hit_order="hilbert")
    batch = _toy_batch()
    hit, _, hit_batch, particle_batch, size = model._unpack(batch)
    task = torch.tensor([RECON, MASK, SIM])
    generator = torch.Generator().manual_seed(0)
    hit_role, _ = model._roles(task, hit, hit_batch, particle_batch, size, generator)
    rank = model._hit_rank(hit, hit_batch, hit_role, size)
    assert rank is not None

    assert len(hit_role[hit_batch == 1].unique()) == 2  # the masked sample has both roles
    for sample in range(size):
        for role in (CONTEXT, TARGET):
            group = (hit_batch == sample) & (hit_role == role)
            count = int(group.sum())
            if count == 0:
                continue
            # Ranks of a group are (k + 0.5) / n, whatever the hits are.
            expected = (torch.arange(count) + 0.5) / count
            torch.testing.assert_close(rank[group].sort().values, expected)

    # One axis at a time, a curve through the origin's octant keeps the order.
    line = torch.zeros(5, 3)
    line[:, 0] = torch.tensor([0.9, 0.1, 0.5, 0.3, 0.7])
    zeros = torch.zeros(5, dtype=torch.long)
    rank = _toy_model(hit_order="z")._hit_rank(line, zeros, zeros + TARGET, 1)
    assert rank is not None
    assert torch.equal(rank.argsort(), line[:, 0].argsort())


def test_mask_particle_prob_shows_whole_particle_sets():
    sizes = tuple((6 + k % 5, 1 + k % 3) for k in range(400))
    batch = _toy_batch(sizes=sizes)
    task = torch.tensor([MASK, RECON, SIM, UNCOND] * 100)

    def roles(prob):
        model = _toy_model(mask_particle_prob=prob)
        hit, _, hit_batch, particle_batch, size = model._unpack(batch)
        generator = torch.Generator().manual_seed(0)
        out = model._roles(task, hit, hit_batch, particle_batch, size, generator)
        return out, particle_batch, generator.get_state()

    (hit_off, particle_off), particle_batch, state_off = roles(0.0)
    (hit_half, particle_half), _, _ = roles(0.5)
    (_, particle_all), _, _ = roles(1.0)
    (_, particle_default), _, state_default = roles(0.0)
    masked = task[particle_batch] == MASK

    # Off: particles of mask samples are absent and no extra random numbers are drawn.
    assert (particle_off[masked] == ABSENT).all()
    assert torch.equal(state_off, state_default)
    assert torch.equal(particle_off, particle_default)
    # The option touches neither the hits nor the particles of the other tasks.
    assert torch.equal(hit_half, hit_off)
    assert torch.equal(particle_half[~masked], particle_off[~masked])
    assert (particle_all[masked] == CONTEXT).all()
    # Half of the mask samples show their particles, always the whole set.
    shown = torch.zeros(len(sizes), dtype=torch.long).index_add_(
        0, particle_batch, (particle_half == CONTEXT).long()
    )
    counts = torch.bincount(particle_batch, minlength=len(sizes))
    mask_samples = task == MASK
    some, every = shown[mask_samples] > 0, shown[mask_samples] == counts[mask_samples]
    assert torch.equal(some, every)
    assert 0.35 < some.float().mean() < 0.65

    with pytest.raises(ValueError):
        _toy_model(mask_particle_prob=1.5)


def test_particle_order_ranks_each_sample_by_descending_pt():
    # Off by default: no ranks and no parameters for them.
    plain = _toy_model()
    assert plain.particle_rank_embed is None
    assert plain._particle_rank(torch.randn(3, 6), torch.zeros(3, dtype=torch.long), 1) is None

    model = _toy_model(particle_order="pt")
    batch = _toy_batch(sizes=((7, 4), (12, 0), (5, 3)))
    _, particle, _, particle_batch, size = model._unpack(batch)
    rank = model._particle_rank(particle, particle_batch, size)
    assert rank is not None
    for sample in range(size):
        chosen = particle_batch == sample
        count = int(chosen.sum())
        # Ranks of a sample are (k + 0.5) / n, the smallest |q / pT| first.
        expected = (torch.arange(count) + 0.5) / count
        torch.testing.assert_close(rank[chosen].sort().values, expected)
        assert torch.equal(rank[chosen].argsort(), particle[chosen, 0].abs().argsort())

    with pytest.raises(ValueError):
        _toy_model(particle_order="eta")


def test_particle_rank_reaches_the_particle_tokens():
    model = _toy_model(particle_order="pt")
    batch = _toy_batch()
    for task in TASKS:
        model.zero_grad()
        model(batch, task=task)["loss"].backward()
        assert all(p.grad is not None for p in model.parameters())

    model.eval()
    hit, particle, hit_batch, particle_batch, size = model._unpack(batch)
    task = torch.full((size,), RECON)
    hit_role, particle_role = model._roles(task, hit, hit_batch, particle_batch, size, None)
    rank = model._particle_rank(particle, particle_batch, size)
    assert rank is not None
    swapped = rank.clone()
    swapped[[0, 1]] = rank[[1, 0]]  # the two particles of the first sample

    def velocity(particle_rank):
        with torch.no_grad():
            return model._velocity(
                hit, torch.ones(len(hit)), hit_role, hit_batch,
                particle, torch.full((len(particle),), 0.5), particle_role, particle_batch, size,
                particle_rank=particle_rank,
            )[1]  # fmt: skip

    # A particle token is told its rank; the other samples do not see the swap.
    assert not torch.allclose(velocity(rank)[:2], velocity(swapped)[:2], atol=1e-5)
    torch.testing.assert_close(velocity(rank)[2:], velocity(swapped)[2:], atol=1e-5, rtol=1e-4)

    out = model.sample(batch, "recon", num_steps=3, generator=torch.Generator().manual_seed(0))
    assert out["particle"].shape == batch["particle"].shape
    assert torch.isfinite(out["particle"]).all()


def test_evaluator_scores_ordered_particles_row_by_row():
    class Echo:
        """Stands in for a model: generates the true sets, the leading two particles swapped."""

        particle_order: Any = "pt"

        def __init__(self, swap):
            self.swap = swap

        def sample(self, batch, task, **kwargs):
            particle = batch["particle"].clone()
            if self.swap:
                particle[[0, 1]] = particle[[1, 0]]
            return {"hit": batch["feat"], "particle": particle}

    hook = SetFlowEvaluator()
    batch = _toy_batch()  # two, no and three particles
    amp = torch.autocast(device_type="cpu", enabled=False)

    def score(model):
        sums, counts, pairs = {}, {}, {}
        hook._sample_metrics(model, batch, None, amp, sums, counts, pairs, {})
        match = sums.get("recon_row_match", 0.0) / counts.get("recon_row_match", 1)
        return match, pairs

    match, pairs = score(Echo(swap=False))
    assert match == 1.0
    assert hook._particle_metrics("recon_row", pairs["recon_row"])["recon_row_mae_qopt"] == 0
    # Swapped rows: the matching still finds the particles, the rows are wrong.
    match, pairs = score(Echo(swap=True))
    assert match == pytest.approx(3 / 5)
    assert hook._particle_metrics("recon", pairs["recon"])["recon_mae_qopt"] == 0
    assert hook._particle_metrics("recon_row", pairs["recon_row"])["recon_row_mae_qopt"] > 0
    # An unordered model has no row to compare with.
    plain = Echo(swap=False)
    plain.particle_order = None
    match, pairs = score(plain)
    assert "recon_row" not in pairs and match == 0.0


@pytest.mark.parametrize("task", [None, *TASKS])
@pytest.mark.parametrize("hit_order", [None, "hilbert"])
def test_every_task_trains_every_parameter(task, hit_order):
    model = _toy_model(hit_order=hit_order)
    output = model(_toy_batch(), task=task)
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    # Sets that are absent from a batch must still leave every parameter in the
    # graph, or DistributedDataParallel fails on the unused ones.
    assert all(p.grad is not None for p in model.parameters())
    if task is not None:
        assert f"loss_{task}" in output


def test_paired_noise_reorders_plain_noise():
    points = np.random.default_rng(0).normal(size=(40, 3)).astype(np.float32)
    np.random.seed(1)
    paired = PairedNoise(key="coord", out_key="noise")({"coord": points})["noise"]
    np.random.seed(1)
    plain = np.random.standard_normal(points.shape).astype(np.float32)
    # The same noise vectors, in an order that brings them closer to the points.
    np.testing.assert_array_equal(np.sort(paired, axis=0), np.sort(plain, axis=0))
    assert ((paired - points) ** 2).sum() < 0.5 * ((plain - points) ** 2).sum()

    empty = PairedNoise(key="coord", out_key="noise")({"coord": points[:0]})["noise"]
    assert empty.shape == (0, 3)


def test_model_uses_paired_noise_except_for_masking():
    model = _toy_model().eval()
    batch = _toy_batch()

    def loss(task, seed):
        noise = torch.Generator().manual_seed(seed)
        data = dict(
            batch,
            hit_noise=torch.randn(batch["feat"].shape, generator=noise),
            particle_noise=torch.randn(batch["particle"].shape, generator=noise),
        )
        with torch.no_grad():
            return model(data, task=task, generator=torch.Generator().manual_seed(0))[f"loss_{task}"]

    for task in ("sim", "recon", "uncond"):
        assert not torch.isclose(loss(task, 0), loss(task, 1))
    # ``mask`` splits the hit set, so it draws its own noise.
    assert torch.equal(loss("mask", 0), loss("mask", 1))


def test_samples_do_not_see_each_other():
    model = _toy_model().eval()
    batch = _toy_batch()
    other = _toy_batch(seed=1)
    # Replace the second and third sample; the first must be unaffected.
    for key, offset in (("feat", "offset"), ("particle", "particle_offset")):
        start = int(batch[offset][0])
        other[key][:start] = batch[key][:start]

    def velocities(data):
        generator = torch.Generator().manual_seed(0)
        task = torch.zeros(3, dtype=torch.long)  # recon: hits are context
        hit, particle, hit_batch, particle_batch, size = model._unpack(data)
        hit_role, particle_role = model._roles(task, hit, hit_batch, particle_batch, size, generator)
        return model._velocity(
            hit, torch.ones(len(hit)), hit_role, hit_batch,
            particle, torch.full((len(particle),), 0.5), particle_role, particle_batch, size,
        )

    with torch.no_grad():
        _, particle_a = velocities(batch)
        _, particle_b = velocities(other)
    torch.testing.assert_close(particle_a[:2], particle_b[:2], atol=1e-5, rtol=1e-4)
    assert not torch.allclose(particle_a[2:], particle_b[2:], atol=1e-5)


def test_evaluator_scores_every_task_and_sampled_sets(data_root):
    dataset = _dataset(data_root, ColliderMLTrackerDataset, shards=(0, 2), min_points=5)
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, collate_fn=collate_fn)
    model = _toy_model(hit_order="hilbert").train()
    scalars = {}
    writer = SimpleNamespace(add_scalar=lambda key, value, step: scalars.update({key: value}))
    hook = SetFlowEvaluator(sample_batches=1, num_steps=2, hit_scale=(2.0, 2.0, 2.0))
    trainer = SimpleNamespace(
        cfg=SimpleNamespace(enable_amp=False, amp_dtype="bfloat16", evaluate=True),
        val_loader=loader,
        model=model,
        logger=logging.getLogger("test_setflow"),
        writer=writer,
        comm_info={"epoch": 0, "iter": 0, "iter_per_epoch": 1},
        parallel_context=SimpleNamespace(device=torch.device("cpu")),
    )
    hook.trainer = cast(Any, trainer)  # HookBase declares ``trainer = None``
    hook.eval()

    expected = {f"val/loss_{task}" for task in TASKS} | {
        "val/loss", "val/sim_chamfer", "val/uncond_chamfer", "val/ref_chamfer",
        "val/sim_track_dist", "val/uncond_track_dist", "val/ref_track_dist",
    }  # fmt: skip
    for prefix in ("recon", "ref"):
        expected |= {f"val/{prefix}_{kind}_{name}" for kind in ("mae", "med") for name in ("qopt", "eta", "phi")}
    # Sets are generated for the first of the two batches; the second is the
    # reference of the feature distances.
    for prefix in ("sim", "uncond", "ref"):
        expected |= {f"val/{prefix}_fd", f"val/{prefix}_kd"}
        expected |= {f"val/features/{prefix}_w1_{name}" for name in FEATURE_NAMES}
    assert set(scalars) == expected
    assert all(np.isfinite(value) for value in scalars.values())
    assert trainer.comm_info["current_metric_value"] == -scalars["val/loss"]
    assert model.training  # the hook leaves the model as it found it

    # ``log_keys`` chooses what goes to the writer; groups of particle columns
    # get a loss and an error of their own.
    everything = dict(scalars)
    scalars.clear()
    keys = ("loss", "loss_recon_angles", "recon_mae_angles", "sim_fd")
    hook = SetFlowEvaluator(
        sample_batches=1, num_steps=2, hit_scale=(2.0, 2.0, 2.0),
        particle_groups={"angles": (1, 3)}, log_keys=keys,
    )  # fmt: skip
    hook.trainer = cast(Any, trainer)
    hook.eval()
    assert set(scalars) == {f"val/{key}" for key in keys}
    assert scalars["val/loss"] == pytest.approx(everything["val/loss"])
    assert scalars["val/sim_fd"] == pytest.approx(everything["val/sim_fd"])
    assert scalars["val/recon_mae_angles"] == pytest.approx(
        0.5 * (everything["val/recon_mae_eta"] + everything["val/recon_mae_phi"])
    )

    # The reference compares the true hits of neighbouring samples, in physical units.
    batch = next(iter(loader))
    hits = torch.tensor_split(batch["feat"] * 2.0, batch["offset"][:-1])
    distances = []
    for index in range(len(hits)):
        d = torch.cdist(hits[(index + 1) % len(hits)].double(), hits[index].double())
        distances.append(0.5 * (d.min(dim=0).values.mean() + d.min(dim=1).values.mean()))
    assert everything["val/ref_chamfer"] == pytest.approx(float(torch.stack(distances).mean()), rel=1e-4)


def test_evaluator_reports_errors_of_matched_particles_in_physical_units():
    hook = SetFlowEvaluator(
        particle_names=("qopt", "eta", "phi", "vx"),
        particle_scale=(2.0, 1.0, 1.0, 1.0),
        match_columns=3,
    )
    assert hook.match_columns == 3 and SetFlowEvaluator().match_columns == 3

    true = torch.randn(4, 4)
    perfect = hook._particle_metrics("recon", [(true[:2], true[:2]), (true[2:], true[2:])])
    assert perfect["recon_mae_qopt"] == 0 and perfect["recon_med_vx"] == 0
    # q/pT off by one normalised unit is two in the units of particle_scale.
    shifted = true + torch.tensor([1.0, 0.0, 0.0, 0.0])
    metrics = hook._particle_metrics("recon", [(shifted, true)])
    assert metrics["recon_mae_qopt"] == pytest.approx(2.0)
    assert metrics["recon_med_qopt"] == pytest.approx(2.0)
    assert metrics["recon_mae_eta"] == 0


def test_particle_loss_by_column_averages_to_the_particle_loss():
    model = _toy_model().eval()
    batch = _toy_batch()
    output = model(batch, task="recon", generator=torch.Generator().manual_seed(0))
    columns = output["particle_column_loss"]
    assert columns.shape == (batch["particle"].shape[1],)
    torch.testing.assert_close(columns.mean(), output["loss_recon"])
    assert "particle_column_loss" not in model.train()(batch, task="recon")

    hook = SetFlowEvaluator(particle_groups={"vertex": (1, 3)})
    losses = hook._losses("recon", output)
    assert losses["loss_recon"] == pytest.approx(output["loss_recon"].item())
    assert losses["loss_recon_vertex"] == pytest.approx(columns[1:3].mean().item())
    assert hook._losses("sim", output) == {}  # no hit was a target


@pytest.mark.parametrize("hit_order", [None, "hilbert"])
def test_sample_keeps_context_and_fills_targets(hit_order):
    model = _toy_model(hit_order=hit_order).eval()
    batch = _toy_batch()
    generator = torch.Generator().manual_seed(0)
    out = model.sample(batch, "mask", num_steps=3, generator=generator)
    context, target = out["hit_role"] == CONTEXT, out["hit_role"] == TARGET
    assert context.any() and target.any()
    assert torch.equal(out["hit"][context], batch["feat"][context])
    assert not torch.isclose(out["hit"][target], batch["feat"][target]).all()
    assert torch.isfinite(out["hit"]).all()

    out = model.sample(batch, "recon", num_steps=3, sampler="euler")
    assert torch.equal(out["hit"], batch["feat"])
    assert out["particle"].shape == batch["particle"].shape


@pytest.mark.parametrize("hit_order", [None, "hilbert"])
def test_encode_gives_per_hit_features_of_each_sample_alone(hit_order):
    model = _toy_model(hit_order=hit_order).eval()
    batch = _toy_batch()
    features = model.encode(batch)
    assert features.shape == (len(batch["feat"]), 32)
    assert model.encode(batch, layer=0).shape == features.shape
    assert not torch.allclose(model.encode(batch, layer=0), features)
    with pytest.raises(ValueError):
        model.encode(batch, layer=2)

    # Replace the second and third sample; the first sample's features must not change.
    other = _toy_batch(seed=1)
    start = int(batch["offset"][0])
    other["feat"][:start] = batch["feat"][:start]
    torch.testing.assert_close(model.encode(other)[:start], features[:start])


def test_panoptic_probe_runs_on_setflow_features(data_root):
    dataset = _dataset(data_root, ColliderMLTrackerDataset, shards=(0, 2), min_points=5)
    loader = torch.utils.data.DataLoader(dataset, batch_size=4, collate_fn=collate_fn)
    model = _toy_model(hit_order="hilbert").train()
    scalars = {}
    writer = SimpleNamespace(add_scalar=lambda key, value, step: scalars.update({key: value}))
    hook = PanopticProbeEvaluator(
        max_train_samples=10, max_test_samples=6, epochs=2, learning_rates=(1e-2,)
    )
    hook.trainer = SimpleNamespace(
        cfg=SimpleNamespace(enable_amp=False, amp_dtype="bfloat16", evaluate=True),
        val_loader=loader,
        model=model,
        logger=logging.getLogger("test_setflow"),
        writer=writer,
        comm_info=dict(epoch=0, iter=0, iter_per_epoch=1),
        parallel_context=SimpleNamespace(device=torch.device("cpu")),
    )
    hook.eval()
    assert "val/panoptic_probe/headline" in scalars
    assert all(np.isfinite(value) for value in scalars.values())
    assert model.training

    scalars.clear()
    hook.log_keys = frozenset(("ari", "thing_f1"))
    hook.eval()
    assert set(scalars) == {"val/panoptic_probe/ari", "val/panoptic_probe/thing_f1"}
