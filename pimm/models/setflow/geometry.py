"""Geometry of flat detector sensors given as model input.

A sensor is a row of 15 numbers in the coordinates of the (normalised) hits:
its centre, its half sides ``A`` and ``B``, and the dual vectors ``A*`` and
``B*`` that give a point's coordinates on the sensor (see ``SensorSurfaces`` in
``pimm/datasets/transform/collider.py``). Nothing here knows which detector
the sensors belong to.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["nearest_sensors", "project_to_sensor", "sensor_starts"]


def project_to_sensor(points: torch.Tensor, sensor: torch.Tensor) -> torch.Tensor:
    """Nearest point of a sensor to a point.

    Args:
        points: ``(..., 3)`` points.
        sensor: ``(..., 15)`` sensors, broadcastable against ``points``.
    """
    center, side_a, side_b, dual_a, dual_b = sensor.split(3, dim=-1)
    offset = points - center
    a = (offset * dual_a).sum(dim=-1, keepdim=True).clamp(-1, 1)
    b = (offset * dual_b).sum(dim=-1, keepdim=True).clamp(-1, 1)
    return center + a * side_a + b * side_b


def sensor_starts(sensor_offset: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """First sensor row and sensor count of each sample, from the cumulative counts."""
    offset = sensor_offset.long()
    starts = F.pad(offset[:-1], (1, 0))
    return starts, offset - starts


@torch.no_grad()
def nearest_sensors(
    points: torch.Tensor,
    point_batch: torch.Tensor,
    sensor: torch.Tensor,
    sensor_offset: torch.Tensor,
    metric: torch.Tensor,
    k: int = 1,
    prefilter: int = 64,
    chunk: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``k`` sensors of its own sample nearest to each point.

    Distances are Euclidean after scaling each coordinate by ``metric`` (the
    physical size of one normalised unit). The search first keeps the
    ``prefilter`` sensors with the nearest centres, then measures the exact
    distance to those, so ``prefilter`` must exceed the number of sensors
    whose centre can be nearer than the centre of the nearest sensor.

    Args:
        points: ``(N, 3)`` points.
        point_batch: ``(N,)`` sample of each point.
        sensor: ``(S, 15)`` sensors of all samples, sample after sample.
        sensor_offset: ``(B,)`` cumulative sensor counts; every sample of a
            point needs at least one sensor.
        metric: ``(3,)`` scale of each coordinate.

    Returns:
        ``(index, distance)``, both ``(N, k)``, nearest first: rows of
        ``sensor`` and distances to them. Where a sample has fewer than ``k``
        sensors the distance is ``inf`` and the index repeats a valid row.
    """
    starts, counts = sensor_starts(sensor_offset)
    most = int(counts.max()) if len(counts) > 0 else 0
    slot = torch.arange(most, device=sensor.device)
    valid = slot < counts[:, None]  # (B, most)
    rows = (starts[:, None] + slot).clamp(max=max(len(sensor) - 1, 0))
    centers = sensor[:, :3][rows] * metric  # (B, most, 3)
    keep = min(prefilter, most)
    index = points.new_zeros((len(points), k), dtype=torch.long)
    distance = points.new_full((len(points), k), float("inf"))
    for start in range(0, len(points), chunk):
        piece = slice(start, start + chunk)
        batch, point = point_batch[piece], points[piece].float()
        coarse = (centers[batch] - (point * metric)[:, None]).pow(2).sum(dim=-1)
        coarse = coarse.masked_fill(~valid[batch], float("inf"))
        near = coarse.topk(keep, dim=1, largest=False)
        candidate = torch.gather(rows[batch], 1, near.indices)  # (n, keep)
        offset = (
            point[:, None] - project_to_sensor(point[:, None], sensor[candidate])
        ) * metric
        exact = offset.pow(2).sum(dim=-1).masked_fill(near.values.isinf(), float("inf"))
        best = exact.topk(min(k, keep), dim=1, largest=False)
        index[piece] = candidate[:, :1]
        index[piece, : best.indices.shape[1]] = torch.gather(candidate, 1, best.indices)
        distance[piece, : best.indices.shape[1]] = best.values.sqrt()
    return index, distance
