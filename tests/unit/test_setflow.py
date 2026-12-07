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
from pimm.datasets.transform.collider import PairedNoise, PhiWedgeCrop
from pimm.engines.hooks.eval.probes.panoptic import PanopticProbeEvaluator
from pimm.engines.hooks.eval.probes.setflow import SetFlowEvaluator
from pimm.models import build_model
from pimm.models.setflow.setflow_v1m1 import (
    CONTEXT,
    MASK,
    RECON,
    SIM,
    TARGET,
    TASKS,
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
        "val/recon_mae_qopt", "val/recon_mae_eta", "val/recon_mae_phi",
        "val/ref_mae_qopt", "val/ref_mae_eta", "val/ref_mae_phi",
    }  # fmt: skip
    assert set(scalars) == expected
    assert all(np.isfinite(value) for value in scalars.values())
    assert trainer.comm_info["current_metric_value"] == -scalars["val/loss"]
    assert model.training  # the hook leaves the model as it found it

    # The reference compares the true hits of neighbouring samples, in physical units.
    batch = next(iter(loader))
    hits = torch.tensor_split(batch["feat"] * 2.0, batch["offset"][:-1])
    distances = []
    for index in range(len(hits)):
        d = torch.cdist(hits[(index + 1) % len(hits)].double(), hits[index].double())
        distances.append(0.5 * (d.min(dim=0).values.mean() + d.min(dim=1).values.mean()))
    assert scalars["val/ref_chamfer"] == pytest.approx(float(torch.stack(distances).mean()), rel=1e-4)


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
