"""Fit the sensor surfaces of the ColliderML tracker (Open Data Detector) from its hits.

ColliderML ships no geometry file, but every tracker hit names its sensor
(``volume_id``, ``layer_id``, ``surface_id``) and the measured hit positions lie
exactly on the sensor's plane. This script fits one flat rectangle per sensor
to the hits of a few shards and writes them to one small ``.npz``:

    python -m pimm.datasets.preprocessing.colliderml_surfaces <data_root> [--shards 0 10]

``<data_root>`` is the ColliderML directory holding ``CERN__ColliderML-Release-1``;
the output defaults to ``<data_root>/derived/odd_tracker_surfaces.npz``. Arrays,
one row per sensor, sorted by ``key``::

    key      int64       sensor_key(volume_id * 1000 + layer_id, surface_id)
    center   (S, 3) f8   centre of the rectangle [mm]
    axis_u   (S, 3) f8   unit vector along the long side
    axis_v   (S, 3) f8   unit vector along the short side
    half_u   (S,)   f8   half length of the long side [mm]
    half_v   (S,)   f8   half length of the short side [mm]; 0 for a line

The rectangle is the smallest one in the sensor plane that holds every hit,
grown by ``--margin``, so it bounds the trapezoidal endcap sensors. Long-strip
hits carry no position along the strip and lie on a line, which is stored as a
rectangle of zero width. ``SensorSurfaces`` (``pimm/datasets/transform/collider.py``)
reads the file.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pyarrow.parquet as pq

from pimm.datasets.colliderml import resolve_shards

__all__ = ["fit_surface", "fit_surfaces", "save_surfaces", "sensor_key"]

_COLUMNS = ("x", "y", "z", "volume_id", "layer_id", "surface_id")
# Larger than any surface_id, to pack (layer, surface) into one integer.
_SURFACE_BASE = 100_000


def sensor_key(layer, surface):
    """Unique integer per sensor from ``layer`` (volume * 1000 + layer) and ``surface_id``."""
    return np.asarray(layer, dtype=np.int64) * _SURFACE_BASE + np.asarray(
        surface, dtype=np.int64
    )


def _positive(axis, center):
    """Flip ``axis`` so that its largest cylindrical component at ``center`` is positive.

    The sign of a fitted axis is arbitrary; fixing it in the (z, phi, r) basis
    keeps the choice the same for every sensor of a ring and under rotations
    of the detector about z.
    """
    radial = np.array([center[0], center[1], 0.0])
    radial /= max(np.linalg.norm(radial), 1e-9)
    basis = np.stack([[0.0, 0.0, 1.0], np.cross([0.0, 0.0, 1.0], radial), radial])
    components = basis @ axis
    return axis if components[np.argmax(np.abs(components))] >= 0 else -axis


def fit_surface(points, margin=0.5, line_tolerance=1e-3, angle_step=0.25):
    """Fit the smallest rectangle that holds coplanar ``points``.

    Args:
        points: ``(N, 3)`` hit positions on one sensor, ``N >= 2``.
        margin: Length added to each half side (not to the zero width of a line).
        line_tolerance: RMS spread below which the points count as collinear.
        angle_step: Step in degrees of the search for the rectangle's orientation.

    Returns:
        ``(center, axis_u, axis_v, half_u, half_v, thickness)``; ``thickness``
        is the largest distance of a point from the fitted plane.
    """
    points = np.asarray(points, dtype=np.float64)
    mean = points.mean(axis=0)
    _, spread, axes = np.linalg.svd(points - mean, full_matrices=False)
    local = (points - mean) @ axes.T
    if spread[1] / np.sqrt(len(points)) < line_tolerance:
        low, high = local[:, 0].min(), local[:, 0].max()
        center = mean + 0.5 * (low + high) * axes[0]
        axis_u = _positive(axes[0], center)
        # Any unit vector across the line: it only fixes the frame.
        axis_v = _positive(np.cross([0.0, 0.0, 1.0], axis_u), center)
        if not np.isfinite(axis_v).all() or np.linalg.norm(axis_v) < 1e-6:
            axis_v = np.array([1.0, 0.0, 0.0])
        axis_v /= np.linalg.norm(axis_v)
        thickness = np.abs(local[:, 1:]).max()
        return center, axis_u, axis_v, 0.5 * (high - low) + margin, 0.0, thickness

    # Bounding box of the in-plane coordinates in every orientation up to 90 degrees.
    angles = np.deg2rad(np.arange(0.0, 90.0, angle_step))
    cos, sin = np.cos(angles)[:, None], np.sin(angles)[:, None]
    first = cos * local[:, 0] + sin * local[:, 1]
    second = -sin * local[:, 0] + cos * local[:, 1]
    low = np.stack([first.min(axis=1), second.min(axis=1)], axis=1)
    high = np.stack([first.max(axis=1), second.max(axis=1)], axis=1)
    best = int(np.argmin(np.prod(high - low, axis=1)))
    frame = np.stack(
        [
            cos[best] * axes[0] + sin[best] * axes[1],
            -sin[best] * axes[0] + cos[best] * axes[1],
        ]
    )
    half = 0.5 * (high[best] - low[best])
    center = mean + (0.5 * (high[best] + low[best])) @ frame
    long, short = (0, 1) if half[0] >= half[1] else (1, 0)
    return (
        center,
        _positive(frame[long], center),
        _positive(frame[short], center),
        half[long] + margin,
        half[short] + margin,
        np.abs(local[:, 2]).max(),
    )


def fit_surfaces(points, keys, min_hits=20, **kwargs):
    """Fit every sensor of ``keys`` with at least ``min_hits`` hits; returns the file's arrays."""
    order = np.argsort(keys, kind="stable")
    unique, starts, counts = np.unique(
        keys[order], return_index=True, return_counts=True
    )
    rows = []
    for start, count in zip(starts, counts):
        if count >= min_hits:
            rows.append(fit_surface(points[order[start : start + count]], **kwargs))
    kept = counts >= min_hits
    names = ("center", "axis_u", "axis_v", "half_u", "half_v", "thickness")
    out = {name: np.array([row[i] for row in rows]) for i, name in enumerate(names)}
    out["key"] = unique[kept]
    out["num_hits"] = counts[kept]
    return out


def save_surfaces(path, surfaces):
    """Write the arrays of :func:`fit_surfaces` that make up the sensor file."""
    np.savez(
        path,
        key=surfaces["key"],
        center=surfaces["center"],
        axis_u=surfaces["axis_u"],
        axis_v=surfaces["axis_v"],
        half_u=surfaces["half_u"],
        half_v=surfaces["half_v"],
    )


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "data_root", help="directory holding CERN__ColliderML-Release-1"
    )
    parser.add_argument("--config", default="ttbar_pu0")
    parser.add_argument(
        "--shards", type=int, nargs=2, default=(0, 10), metavar=("START", "STOP")
    )
    parser.add_argument(
        "--margin", type=float, default=0.5, help="mm added to each half side"
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out = args.out or os.path.join(
        args.data_root, "derived", "odd_tracker_surfaces.npz"
    )

    columns: dict[str, list] = {name: [] for name in _COLUMNS}
    for _, shard, hits_path, _ in resolve_shards(
        args.data_root, args.config, args.shards
    ):
        table = pq.read_table(hits_path, columns=list(_COLUMNS))
        for name in _COLUMNS:
            values = table.column(name).combine_chunks().values
            columns[name].append(values.to_numpy(zero_copy_only=False))
        print(f"read shard {shard}", flush=True)
    data = {name: np.concatenate(parts) for name, parts in columns.items()}
    points = np.stack([data["x"], data["y"], data["z"]], axis=1)
    layer = data["volume_id"].astype(np.int64) * 1000 + data["layer_id"]
    surfaces = fit_surfaces(
        points, sensor_key(layer, data["surface_id"]), margin=args.margin
    )
    thickness = surfaces["thickness"]
    print(
        f"{len(surfaces['key'])} sensors from {len(points)} hits; "
        f"{int((surfaces['half_v'] == 0).sum())} are lines; "
        f"largest distance of a hit from its plane {thickness.max():.2g} mm"
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_surfaces(out, surfaces)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
