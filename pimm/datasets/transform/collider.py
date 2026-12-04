"""Transforms for collider tracker events (see ``pimm/datasets/colliderml.py``)."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .common import TRANSFORMS, index_operator

__all__ = ["PairedNoise", "ParticleTrackParams", "PhiWedgeCrop", "Standardize"]

_PARTICLE_KEYS = (
    "particle_momentum",
    "particle_vertex",
    "particle_charge",
    "particle_pdg",
    "particle_primary",
)
# Larger than any ``layer`` value, to pack (particle, layer) into one integer.
_LAYER_BASE = 100_000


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
