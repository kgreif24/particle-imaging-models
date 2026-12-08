"""Transforms for collider tracker events (see ``pimm/datasets/colliderml.py``)."""

import os

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .common import TRANSFORMS, index_operator

__all__ = [
    "PairedNoise",
    "ParticleSpecies",
    "ParticleTrackParams",
    "PhiWedgeCrop",
    "SensorSurfaces",
    "Standardize",
]

_PARTICLE_KEYS = (
    "particle_momentum",
    "particle_vertex",
    "particle_charge",
    "particle_pdg",
    "particle_primary",
)
# Larger than any ``layer`` value, to pack (particle, layer) into one integer.
_LAYER_BASE = 100_000
# Larger than any surface_id, to pack (layer, surface) into one integer.
_SURFACE_BASE = 100_000


def sensor_key(layer, surface):
    """Unique integer per sensor from ``layer`` (volume * 1000 + layer) and ``surface_id``."""
    return np.asarray(layer, dtype=np.int64) * _SURFACE_BASE + np.asarray(
        surface, dtype=np.int64
    )


@TRANSFORMS.register_module()
class PhiWedgeCrop:
    """Keep the hits in an azimuthal wedge and the particles seen in it.

    Hits with azimuth within ``width / 2`` of the wedge centre are kept. A
    particle is kept when its hits inside the wedge lie on at least
    ``min_layers`` distinct layers and its transverse momentum is at least
    ``min_pt``; ``instance_particle`` is rewritten to index the kept particles
    (``-1`` for hits of dropped particles). With ``rotate`` the event is
    rotated about z so the wedge centre lies on the +x axis, which gives every
    wedge the same support and makes particle azimuths relative to the wedge.

    Args:
        width: Opening angle of the wedge in radians.
        phi_center: Fixed wedge centre in radians; ``None`` draws it uniformly.
        rotate: Rotate hits, momenta and vertices into the wedge frame.
        min_layers: Minimum distinct layers a kept particle hits in the wedge.
        min_pt: Minimum transverse momentum of a kept particle in GeV.
        primary_only: Keep only particles flagged ``primary``.
    """

    def __init__(
        self,
        width,
        phi_center=None,
        rotate=True,
        min_layers=3,
        min_pt=0.5,
        primary_only=False,
    ):
        self.width = float(width)
        self.phi_center = phi_center
        self.rotate = bool(rotate)
        self.min_layers = int(min_layers)
        self.min_pt = float(min_pt)
        self.primary_only = bool(primary_only)

    def __call__(self, data_dict):
        coord = data_dict["coord"]
        center = self.phi_center
        if center is None:
            center = np.random.uniform(-np.pi, np.pi)
        dphi = np.arctan2(coord[:, 1], coord[:, 0]) - center
        dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
        data_dict = index_operator(data_dict, np.abs(dphi) < 0.5 * self.width)

        link = data_dict["instance_particle"][:, 0]
        num_particles = len(data_dict["particle_charge"])
        linked = link >= 0
        pairs = np.unique(link[linked] * _LAYER_BASE + data_dict["layer"][linked, 0])
        layers = np.bincount(pairs // _LAYER_BASE, minlength=num_particles)
        momentum = data_dict["particle_momentum"]
        select = (layers >= self.min_layers) & (
            np.hypot(momentum[:, 0], momentum[:, 1]) >= self.min_pt
        )
        if self.primary_only:
            select &= data_dict["particle_primary"]

        # The extra last slot maps unlinked hits (-1) to -1.
        new_index = np.full(num_particles + 1, -1, dtype=np.int64)
        new_index[:-1][select] = np.arange(int(select.sum()))
        data_dict["instance_particle"] = new_index[link][:, None]
        for key in _PARTICLE_KEYS:
            data_dict[key] = data_dict[key][select]

        if self.rotate:
            c, s = np.cos(center), np.sin(center)
            rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            for key in ("coord", "particle_momentum", "particle_vertex"):
                # Row vectors times R(center) rotate by -center.
                data_dict[key] = data_dict[key] @ rotation
        data_dict["wedge_phi"] = float(center)
        return data_dict


@TRANSFORMS.register_module()
class ParticleTrackParams:
    """Build the per-particle array ``particle`` from momenta and vertices.

    Columns: ``q / pT`` [1/GeV], pseudorapidity, azimuth [rad], then the three
    production-vertex coordinates as ``asinh(v / vertex_scale)``, which is
    linear for prompt particles and logarithmic for displaced ones. Run after
    :class:`PhiWedgeCrop` for an azimuth relative to the wedge centre.

    Args:
        vertex_scale: Scale in mm for each vertex coordinate.
    """

    def __init__(self, vertex_scale=(1.0, 1.0, 50.0)):
        self.vertex_scale = np.asarray(vertex_scale, dtype=np.float32)

    def __call__(self, data_dict):
        px, py, pz = data_dict["particle_momentum"].T
        pt = np.maximum(np.hypot(px, py), 1e-6)
        kinematics = np.stack(
            [data_dict["particle_charge"] / pt, np.arcsinh(pz / pt), np.arctan2(py, px)],
            axis=1,
        )
        vertex = np.arcsinh(data_dict["particle_vertex"] / self.vertex_scale)
        data_dict["particle"] = np.concatenate([kinematics, vertex], axis=1).astype(np.float32)
        return data_dict


@TRANSFORMS.register_module()
class ParticleSpecies:
    """Add the species of every particle as the class label ``particle_species``.

    ``particle_species`` is ``(M,)`` int64: the position of ``|pdg|`` in
    ``pdg_codes`` (antiparticles share the class; the sign of the charge is in
    ``q / pT``), or ``len(pdg_codes)`` for every other species.

    Args:
        pdg_codes: Absolute PDG codes of the named species.
    """

    def __init__(self, pdg_codes=(11, 13, 211, 321, 2212)):
        self.pdg_codes = np.asarray(pdg_codes, dtype=np.int64)

    def __call__(self, data_dict):
        match = np.abs(data_dict["particle_pdg"])[:, None] == self.pdg_codes
        data_dict["particle_species"] = np.where(
            match.any(axis=1), match.argmax(axis=1), len(self.pdg_codes)
        ).astype(np.int64)
        return data_dict


@TRANSFORMS.register_module()
class Standardize:
    """Shift and scale the columns of one array: ``(x - center) / scale``.

    Args:
        key: Key of the ``(N, C)`` array to transform.
        center: Value subtracted from each column, length ``C``.
        scale: Value each column is divided by, length ``C``.
    """

    def __init__(self, key, center, scale):
        self.key = key
        self.center = np.asarray(center, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)

    def __call__(self, data_dict):
        data_dict[self.key] = (data_dict[self.key] - self.center) / self.scale
        return data_dict


@TRANSFORMS.register_module()
class PairedNoise:
    """Standard normal noise, paired with the rows of a set by optimal transport.

    Draws one noise vector per row of ``data_dict[key]`` and orders them so the
    summed squared distance between each row and its noise vector is minimal.
    A flow model that moves each element from its paired noise vector learns
    short paths that do not cross, instead of averaging over every way to
    assign noise to elements. The noise vectors are still an i.i.d. normal
    set, so sampling starts from plain noise as before. Run it on standardised
    arrays, where unit noise has the scale of the data.

    Args:
        key: Key of the ``(N, C)`` array to pair noise with.
        out_key: Key for the ``(N, C)`` noise; row ``i`` belongs to row ``i``.
    """

    def __init__(self, key, out_key):
        self.key = key
        self.out_key = out_key

    def __call__(self, data_dict):
        points = data_dict[self.key]
        noise = np.random.standard_normal(points.shape).astype(np.float32)
        if len(points) > 1:
            rows, cols = linear_sum_assignment(cdist(noise, points, "sqeuclidean"))
            paired = np.empty_like(noise)
            paired[cols] = noise[rows]
            noise = paired
        data_dict[self.out_key] = noise
        return data_dict


@TRANSFORMS.register_module()
class SensorSurfaces:
    """Add the detector sensors that a phi wedge can see, as a set of flat rectangles.

    Run after :class:`PhiWedgeCrop`. Reads the sensor file written by
    ``pimm/datasets/preprocessing/colliderml_surfaces.py``, keeps the sensors
    whose azimuthal range overlaps the wedge, and expresses them in the
    coordinates of the standardised hits (rotated into the wedge frame, then
    ``(x - center) / scale``). Adds::

        sensor        (M, 15) float32  centre, half sides A and B, dual vectors A*, B*
        sensor_layer  (M, 1)  int64    ``layer`` of each sensor (bookkeeping, for metrics)
        hit_sensor    (N, 1)  int64    row of ``sensor`` each hit lies on; -1 if not listed

    A sensor is the set ``centre + a * A + b * B`` with ``|a|, |b| <= 1``. The
    dual vectors give a point's coordinates on it, ``a = (x - centre) . A*``
    and ``b = (x - centre) . B*``; clipping them to ``[-1, 1]`` yields the
    nearest point of the sensor in physical space, whatever ``scale`` is. A
    line sensor has ``B = B* = 0``. The sensors are a description of the
    detector and carry no ids: a model that takes them as input can be handed
    another detector's sensors.

    Args:
        width: Opening angle of the wedge in radians (as in ``PhiWedgeCrop``).
        center, scale: Standardisation of the hit coordinates (as in ``Standardize``).
        geometry_file: Sensor file; ``None`` reads
            ``$COLLIDERML_DATA_DIR/derived/odd_tracker_surfaces.npz``.
        rotate: Whether ``PhiWedgeCrop`` rotated the event into the wedge frame.
    """

    _cache: dict = {}

    def __init__(self, width, center, scale, geometry_file=None, rotate=True):
        self.width = float(width)
        self.center = np.asarray(center, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.geometry_file = geometry_file
        self.rotate = bool(rotate)

    def _geometry(self):
        """Sensor arrays of the file, loaded once per process."""
        path = self.geometry_file
        if path is None:
            path = os.path.join(
                os.environ["COLLIDERML_DATA_DIR"], "derived", "odd_tracker_surfaces.npz"
            )
        if path not in self._cache:
            with np.load(path) as data:
                geometry = {name: data[name] for name in data.files}
            half_u = geometry["half_u"][:, None] * geometry["axis_u"]
            half_v = geometry["half_v"][:, None] * geometry["axis_v"]
            center = geometry["center"]
            phi = np.arctan2(center[:, 1], center[:, 0])
            corners = np.stack(
                [center + i * half_u + j * half_v for i in (-1, 1) for j in (-1, 1)], axis=1
            )
            corner_phi = np.arctan2(corners[..., 1], corners[..., 0]) - phi[:, None]
            geometry["phi"] = phi
            geometry["phi_span"] = np.abs((corner_phi + np.pi) % (2 * np.pi) - np.pi).max(axis=1)
            self._cache[path] = geometry
        return self._cache[path]

    def __call__(self, data_dict):
        geometry = self._geometry()
        phi_center = data_dict["wedge_phi"]
        dphi = (geometry["phi"] - phi_center + np.pi) % (2 * np.pi) - np.pi
        rows = np.flatnonzero(np.abs(dphi) < 0.5 * self.width + geometry["phi_span"])

        rotation = np.eye(3)
        if self.rotate:
            c, s = np.cos(phi_center), np.sin(phi_center)
            rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        axis_u = geometry["axis_u"][rows] @ rotation
        axis_v = geometry["axis_v"][rows] @ rotation
        half_u = geometry["half_u"][rows, None]
        half_v = geometry["half_v"][rows, None]
        flat = half_v > 0
        data_dict["sensor"] = np.concatenate(
            [
                (geometry["center"][rows] @ rotation - self.center) / self.scale,
                half_u * axis_u / self.scale,
                half_v * axis_v / self.scale,
                axis_u * self.scale / half_u,
                np.where(flat, axis_v * self.scale / np.where(flat, half_v, 1.0), 0.0),
            ],
            axis=1,
        ).astype(np.float32)
        data_dict["sensor_layer"] = (geometry["key"][rows] // _SURFACE_BASE)[:, None]

        # Row of each hit's sensor among the kept ones.
        keys = sensor_key(data_dict["layer"][:, 0], data_dict["surface"][:, 0])
        position = np.minimum(np.searchsorted(geometry["key"], keys), len(geometry["key"]) - 1)
        local = np.full(len(geometry["key"]), -1, dtype=np.int64)
        local[rows] = np.arange(len(rows))
        hit_sensor = np.where(geometry["key"][position] == keys, local[position], -1)
        data_dict["hit_sensor"] = hit_sensor[:, None]
        if "index_valid_keys" in data_dict:
            data_dict["index_valid_keys"] = [*data_dict["index_valid_keys"], "hit_sensor"]
        return data_dict
