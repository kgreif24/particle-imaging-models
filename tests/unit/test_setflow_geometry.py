"""Sensor surfaces as model input: fitting, the transform, and SetFlow-v1m2."""

import logging
import math
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")

from pimm.datasets.preprocessing.colliderml_surfaces import (
    fit_surface,
    fit_surfaces,
    save_surfaces,
    sensor_key,
)
from pimm.datasets.transform.collider import PhiWedgeCrop, SensorSurfaces, Standardize
from pimm.datasets.utils import collate_fn
from pimm.engines.hooks.eval.probes.setflow import SetFlowEvaluator
from pimm.models import build_model
from pimm.models.setflow.geometry import nearest_sensors, project_to_sensor
from pimm.models.setflow.setflow_v1m1 import TASKS, SetFlow
from pimm.models.setflow.setflow_v1m2 import SetFlowGeometry
from pimm.models.utils import offset2batch

WIDTH = math.pi / 2
CENTER = (300.0, 0.0, 0.0)
SCALE = (200.0, 150.0, 400.0)
RADII = (100.0, 300.0, 500.0)
NUM_PHI = 12
HALF_Z = 60.0


def _half_width(radius):
    """Half side along phi of the toy sensors of a layer: they tile the cylinder."""
    return radius * math.tan(math.pi / NUM_PHI)


def _toy_hits(rng, num_hits):
    """Hits on a toy barrel: three layers of twelve flat sensors that face the beam."""
    layer = rng.integers(len(RADII), size=num_hits)
    surface = rng.integers(NUM_PHI, size=num_hits)
    radius = np.asarray(RADII)[layer]
    phi = 2 * np.pi * surface / NUM_PHI
    along = rng.uniform(-1, 1, num_hits) * radius * math.tan(math.pi / NUM_PHI)
    coord = np.stack(
        [
            radius * np.cos(phi) - along * np.sin(phi),
            radius * np.sin(phi) + along * np.cos(phi),
            rng.uniform(-HALF_Z, HALF_Z, num_hits),
        ],
        axis=1,
    )
    return coord, (layer + 1) * 1000, surface + 1


@pytest.fixture(scope="module")
def geometry_file(tmp_path_factory):
    """Sensor file fitted to hits of the toy barrel, corners included."""
    rng = np.random.default_rng(0)
    coord, layer, surface = _toy_hits(rng, 20000)
    surfaces = fit_surfaces(coord, sensor_key(layer, surface), margin=1.0)
    assert len(surfaces["key"]) == len(RADII) * NUM_PHI
    assert surfaces["thickness"].max() < 1e-9
    path = tmp_path_factory.mktemp("geometry") / "surfaces.npz"
    save_surfaces(path, surfaces)
    return str(path)


def _toy_sample(geometry_file, seed, num_hits=40, phi_center=None):
    """One wedge of toy hits with its sensors, as the recipe's transforms build it."""
    rng = np.random.default_rng(seed)
    if phi_center is None:
        phi_center = rng.uniform(-np.pi, np.pi)
    coord, layer, surface = _toy_hits(rng, num_hits)
    data = {
        "coord": coord.astype(np.float32),
        "layer": layer[:, None].astype(np.int32),
        "surface": surface[:, None].astype(np.int32),
        "instance_particle": np.full((num_hits, 1), -1, dtype=np.int64),
        "particle_momentum": np.zeros((0, 3), dtype=np.float32),
        "particle_vertex": np.zeros((0, 3), dtype=np.float32),
        "particle_charge": np.zeros(0, dtype=np.float32),
        "particle_pdg": np.zeros(0, dtype=np.int64),
        "particle_primary": np.zeros(0, dtype=bool),
        "index_valid_keys": ["coord", "layer", "surface", "instance_particle"],
    }
    data = PhiWedgeCrop(width=WIDTH, phi_center=phi_center, min_layers=1, min_pt=0.0)(
        data
    )
    data = Standardize("coord", CENTER, SCALE)(data)
    return SensorSurfaces(WIDTH, CENTER, SCALE, geometry_file=geometry_file)(data)


def _toy_batch(geometry_file, seeds=(0, 1, 2)) -> dict[str, Any]:
    """Packed batch of toy wedges, each with two random particles."""
    generator = torch.Generator().manual_seed(0)
    samples = []
    for seed in seeds:
        data = _toy_sample(geometry_file, seed)
        samples.append(
            {
                "feat": torch.from_numpy(data["coord"]),
                "offset": torch.tensor([len(data["coord"])]),
                "particle": torch.randn(2, 6, generator=generator),
                "particle_offset": torch.tensor([2]),
                "sensor": torch.from_numpy(data["sensor"]),
                "sensor_offset": torch.tensor([len(data["sensor"])]),
                "sensor_layer": torch.from_numpy(data["sensor_layer"]),
                "hit_sensor": torch.from_numpy(data["hit_sensor"]),
            }
        )
    return cast(dict[str, Any], collate_fn(samples))


def _last(head) -> Any:
    """Output layer of a head."""
    assert isinstance(head[-1], torch.nn.Linear)
    return head[-1]


def _toy_model(**kwargs: Any) -> SetFlowGeometry:
    torch.manual_seed(0)
    cfg = {
        "type": "SetFlow-v1m2",
        "embed_dim": 32,
        "depth": 2,
        "num_heads": 2,
        "num_bands": 4,
        "metric_scale": SCALE,
        "enable_flash": False,
    }
    model = build_model(cfg | kwargs)
    assert isinstance(model, SetFlowGeometry)
    # The heads start at zero; give them weights so outputs depend on the inputs.
    for head in (model.hit_head, model.particle_head):
        torch.nn.init.normal_(_last(head).weight, std=0.1)
    return model


def test_fit_surface_recovers_rectangles_and_lines():
    rng = np.random.default_rng(1)
    center = np.array([120.0, -40.0, 300.0])
    axis_u = np.array([0.0, 0.6, 0.8])
    axis_v = np.array([1.0, 0.0, 0.0])
    local = rng.uniform(-1, 1, (500, 2))
    local[:4] = [[-1, -1], [-1, 1], [1, -1], [1, 1]]
    points = center + 30.0 * local[:, :1] * axis_u + 8.0 * local[:, 1:] * axis_v
    fit_center, fit_u, fit_v, half_u, half_v, thickness = fit_surface(
        points, margin=0.0
    )
    # The orientation is searched in steps of a quarter degree.
    aligned = math.cos(math.radians(0.25))
    np.testing.assert_allclose(fit_center, center, atol=1e-6)
    assert abs(fit_u @ axis_u) > aligned and abs(fit_v @ axis_v) > aligned
    assert (half_u, half_v) == pytest.approx((30.0, 8.0), abs=0.1)
    assert thickness < 1e-9

    # Hits without a second coordinate: a line, stored with zero width.
    line = center + 30.0 * local[:, :1] * axis_u
    _, fit_u, _, half_u, half_v, _ = fit_surface(line, margin=0.5)
    assert abs(fit_u @ axis_u) == pytest.approx(1.0, abs=1e-6)
    assert half_u == pytest.approx(30.5, abs=1e-6) and half_v == 0.0


def test_sensor_surfaces_lists_the_sensors_of_the_wedge(geometry_file):
    data = _toy_sample(geometry_file, seed=3, num_hits=200)
    sensor, hit_sensor = data["sensor"], data["hit_sensor"][:, 0]
    assert sensor.shape[1] == 15 and sensor.dtype == np.float32
    assert len(data["coord"]) > 10 and (hit_sensor >= 0).all()
    # A quarter wedge sees 3 or 4 of the 12 sensors of each layer centre-on, plus
    # the ones whose corners reach into it.
    assert len(RADII) * 3 <= len(sensor) <= len(RADII) * 6
    assert (data["sensor_layer"][hit_sensor, 0] == data["layer"][:, 0]).all()

    # Every hit lies on the sensor it is assigned to, and on no nearer one.
    hits = torch.from_numpy(data["coord"])
    own = torch.from_numpy(sensor[hit_sensor])
    scale = torch.tensor(SCALE)
    distance = ((project_to_sensor(hits, own) - hits) * scale).norm(dim=1)
    assert distance.max() < 1e-3
    batch = torch.zeros(len(hits), dtype=torch.long)
    offset = torch.tensor([len(sensor)])
    index, nearest = nearest_sensors(
        hits, batch, torch.from_numpy(sensor), offset, scale
    )
    assert nearest.max() < 1e-3
    # Toy sensors of one layer touch at their edges; elsewhere the choice is unique.
    interior = (index[:, 0] == torch.from_numpy(hit_sensor)).float().mean()
    assert interior > 0.95

    # A point off a sensor is projected along the sensor's normal in physical space:
    # with the wedge centred on a sensor, that sensor is the plane x = radius.
    data = _toy_sample(geometry_file, seed=3, num_hits=200, phi_center=0.0)
    sensor = data["sensor"]
    radius = RADII[1]
    point = (np.array([[radius + 7.0, 5.0, 10.0]]) - CENTER) / SCALE
    rows = np.flatnonzero(data["sensor_layer"][:, 0] == 2000)
    projected = project_to_sensor(
        torch.from_numpy(point).float(), torch.from_numpy(sensor[rows])
    ).numpy()
    physical = projected * SCALE + CENTER
    best = np.linalg.norm(physical - [radius + 7.0, 5.0, 10.0], axis=1).argmin()
    np.testing.assert_allclose(physical[best], [radius, 5.0, 10.0], atol=1e-3)


def test_nearest_sensors_matches_brute_force(geometry_file):
    batch = _toy_batch(geometry_file)
    generator = torch.Generator().manual_seed(0)
    points = torch.randn(batch["feat"].shape, generator=generator)
    hit_batch = offset2batch(batch["offset"])
    metric = torch.tensor(SCALE)
    index, distance = nearest_sensors(
        points, hit_batch, batch["sensor"], batch["sensor_offset"], metric, k=3, chunk=7
    )
    starts = torch.nn.functional.pad(batch["sensor_offset"][:-1], (1, 0))
    for row in range(len(points)):
        sample = int(hit_batch[row])
        rows = torch.arange(int(starts[sample]), int(batch["sensor_offset"][sample]))
        offered = project_to_sensor(points[row], batch["sensor"][rows])
        exact = ((offered - points[row]) * metric).norm(dim=1)
        best = exact.topk(3, largest=False)
        torch.testing.assert_close(distance[row], best.values, atol=1e-4, rtol=1e-4)
        assert torch.equal(index[row], rows[best.indices])

    # More neighbours than sensors: the surplus is marked by an infinite distance.
    few = batch["sensor"][:2]
    index, distance = nearest_sensors(
        points[:5],
        torch.zeros(5, dtype=torch.long),
        few,
        torch.tensor([2]),
        metric,
        k=3,
    )
    assert torch.isfinite(distance[:, :2]).all() and torch.isinf(distance[:, 2]).all()
    assert (index < 2).all()


def test_defaults_are_setflow_v1m1(geometry_file):
    batch = _toy_batch(geometry_file)
    outputs = []
    for name in ("SetFlow-v1m1", "SetFlow-v1m2"):
        torch.manual_seed(0)
        cfg = {
            "type": name,
            "embed_dim": 32,
            "depth": 2,
            "num_heads": 2,
            "num_bands": 4,
        }
        model = build_model(cfg | {"hit_order": "hilbert", "enable_flash": False})
        assert isinstance(model, SetFlow)
        torch.nn.init.normal_(_last(model.hit_head).weight, std=0.1)
        outputs.append(model(batch, generator=torch.Generator().manual_seed(1)))
    assert outputs[0].keys() == outputs[1].keys()
    for key, value in outputs[0].items():
        torch.testing.assert_close(outputs[1][key], value)


VARIANTS = {
    "x": {"hit_prediction": "x"},
    "pointer": {"hit_prediction": "x", "sensor_pointer": True},
    "keys": {
        "hit_prediction": "x",
        "sensor_pointer": True,
        "pointer_keys": True,
        "pointer_loss_weight": 1.0,
    },
    "tokens": {
        "hit_prediction": "x",
        "sensor_pointer": True,
        "pointer_keys": True,
        "pointer_loss_weight": 1.0,
        "sensor_tokens": True,
    },
    "v-pointer": {
        "sensor_pointer": True,
        "pointer_keys": True,
        "pointer_loss_weight": 1.0,
    },
    "v-tokens": {"sensor_tokens": True},
    "v-features": {"sensor_features": True},
}


@pytest.mark.parametrize("task", [None, *TASKS])
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_every_task_trains_every_parameter(geometry_file, variant, task):
    model = _toy_model(hit_order="hilbert", **VARIANTS[variant])
    output = model(_toy_batch(geometry_file), task=task)
    assert all(torch.isfinite(value).all() for value in output.values())
    output["loss"].backward()
    # As for SetFlow-v1m1: no parameter may drop out of the graph.
    assert all(p.grad is not None for p in model.parameters())
    if VARIANTS[variant].get("sensor_pointer"):
        assert 0 <= output["pointer_acc"] <= output["pointer_offered"] <= 1


def test_x_prediction_loss_is_the_capped_velocity_loss(geometry_file):
    """With ``x`` the head output is the clean hit, scored as ``|x - x_true|^2 / max(1 - t, eps)^2``."""
    model = _toy_model(hit_prediction="x", time_eps=0.25)
    # A constant prediction, so the expected loss is known in closed form.
    torch.nn.init.zeros_(_last(model.hit_head).weight)
    constant = torch.tensor([0.3, -0.2, 0.1])
    with torch.no_grad():
        _last(model.hit_head).bias.copy_(constant)
    batch = _toy_batch(geometry_file)
    output = model(batch, task="uncond", generator=torch.Generator().manual_seed(5))
    # Redraw the flow times of that call: tasks are fixed, then one time per sample.
    time = torch.rand(3, generator=torch.Generator().manual_seed(5))
    time = time[offset2batch(batch["offset"])]
    expected = (constant - batch["feat"]).pow(2).mean(dim=1) / (1 - time).clamp(
        min=0.25
    ) ** 2
    assert output["hit_loss"].item() == pytest.approx(expected.mean().item(), rel=1e-3)


@pytest.mark.parametrize("prediction", ["x", "v"])
def test_sharp_pointer_and_snap_put_hits_on_sensors(geometry_file, prediction):
    batch = _toy_batch(geometry_file)
    hit_batch = offset2batch(batch["offset"])
    metric = torch.tensor(SCALE)

    def surface_distance(hits):
        return nearest_sensors(
            hits, hit_batch, batch["sensor"], batch["sensor_offset"], metric
        )[1]

    model = _toy_model(
        hit_prediction=prediction, sensor_pointer=True, hit_order="hilbert"
    ).eval()
    generator = torch.Generator().manual_seed(0)
    kwargs = {"num_steps": 3, "sampler": "euler"}
    loose = model.sample(batch, "uncond", generator=generator, **kwargs)["hit"]
    assert surface_distance(loose).mean() > 1.0

    # Snapping moves every generated hit onto its nearest sensor.
    generator = torch.Generator().manual_seed(0)
    snapped = model.sample(batch, "uncond", snap=True, generator=generator, **kwargs)[
        "hit"
    ]
    assert surface_distance(snapped).max() < 1e-3
    offset = ((snapped - loose) * metric).norm(dim=1)
    torch.testing.assert_close(
        offset, surface_distance(loose)[:, 0], atol=1e-3, rtol=1e-3
    )

    # A pointer that is sure of its sensor (high sharpness, open gate) predicts on-sensor hits.
    with torch.no_grad():
        _last(model.pointer_head).bias.copy_(torch.tensor([12.0, 30.0]))
    sharp = model.sample(batch, "uncond", generator=generator, **kwargs)["hit"]
    assert surface_distance(sharp).max() < 1e-2

    # Context hits are left alone.
    out = model.sample(batch, "recon", snap=True, **kwargs)
    assert torch.equal(out["hit"], batch["feat"])


def test_evaluator_scores_hits_against_sensors(geometry_file):
    batches = [
        _toy_batch(geometry_file, seeds=(0, 1, 2)),
        _toy_batch(geometry_file, seeds=(3, 4)),
    ]
    model = _toy_model(hit_prediction="x", sensor_pointer=True, hit_order="hilbert")
    scalars = {}
    writer = SimpleNamespace(
        add_scalar=lambda key, value, step: scalars.update({key: value})
    )
    hook = SetFlowEvaluator(sample_batches=2, num_steps=2, hit_scale=SCALE)
    loader = SimpleNamespace(
        dataset=batches, batch_size=None, num_workers=0, collate_fn=lambda batch: batch
    )
    trainer = SimpleNamespace(
        cfg=SimpleNamespace(enable_amp=False, amp_dtype="bfloat16", evaluate=True),
        val_loader=loader,
        model=model,
        logger=logging.getLogger("test_setflow_geometry"),
        writer=writer,
        comm_info={"epoch": 0, "iter": 0, "iter_per_epoch": 1},
        parallel_context=SimpleNamespace(device=torch.device("cpu")),
    )
    hook.trainer = cast(Any, trainer)
    hook.eval()

    for task in ("sim", "uncond"):
        for name in ("surface_dist", "on_surface", "sensor_match", "layer_match"):
            assert np.isfinite(scalars[f"val/{task}_{name}"])
        assert (
            0
            <= scalars[f"val/{task}_sensor_match"]
            <= scalars[f"val/{task}_layer_match"]
            <= 1
        )
        # Moving hits onto sensors is a small change next to the size of the wedge.
        assert scalars[f"val/{task}_snap_chamfer"] == pytest.approx(
            scalars[f"val/{task}_chamfer"], rel=0.5
        )
    # The true hits lie on the listed sensors.
    assert scalars["val/truth_surface_dist"] < 1e-3
    assert 0 < scalars["val/ref_layer_match"] <= 1
