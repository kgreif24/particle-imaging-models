"""Summary features of hit sets, and distances between two samples of them.

A fast check of a generator of hit sets (see ``SetFlowEvaluator``). Every set
of hits is reduced to a few numbers, :data:`FEATURE_NAMES`, and generated sets
are compared with real ones through the distributions of these feature
vectors: the Fréchet distance between Gaussian fits and a kernel distance
(the constructions of FID and KID, with these features in place of the
activations of a pretrained network), plus the Wasserstein distance of each
feature alone, which says where two samples differ. A classifier two-sample
test is the sharper tool; this one costs nothing next to the sampling.

The features need hit positions only, in a frame with the beam along z:

- ``r_q10``, ``r_q50``, ``r_q90``: quantiles of the transverse radius.
- ``absz_q50``, ``absz_q90``: quantiles of ``|z|``.
- ``eta_std``, ``phi_std``: spread of the hits' pseudorapidity and azimuth as
  seen from the origin.
- ``nn_dist``: mean ``log10`` distance from a hit to its nearest neighbour.
- ``pair_deta``, ``pair_dr_narrow``, ``pair_dr_wide``: ``log10`` of the
  fraction of hit pairs within ``|d eta| < 0.01``, ``dR < 0.05`` and
  ``dR < 0.2`` of each other. The hits of a prompt track share a
  pseudorapidity and, for a stiff track, a direction, so these measure how
  much the hits line up into tracks; hits scattered around the true tracks
  score low.
"""

from __future__ import annotations

import math

import numpy as np
import torch

__all__ = [
    "FEATURE_NAMES",
    "frechet_distance",
    "hit_set_features",
    "kernel_distance",
    "sample_distances",
    "wasserstein_1d",
]

FEATURE_NAMES = (
    "r_q10",
    "r_q50",
    "r_q90",
    "absz_q50",
    "absz_q90",
    "eta_std",
    "phi_std",
    "nn_dist",
    "pair_deta",
    "pair_dr_narrow",
    "pair_dr_wide",
)

_DETA, _DR_NARROW, _DR_WIDE = 0.01, 0.05, 0.2
# Floor of the nearest-neighbour distance, in the units of the hits.
_MIN_DISTANCE = 1e-3


def hit_set_features(hits: torch.Tensor) -> torch.Tensor:
    """Features of one set of hits.

    Args:
        hits: ``(N, 3)`` positions x, y, z with the beam along z, ``N >= 2``.

    Returns:
        ``(len(FEATURE_NAMES),)`` float64 features, in the order of ``FEATURE_NAMES``.
    """
    if len(hits) < 2:
        raise ValueError("hit_set_features needs at least two hits")
    hits = hits.double()
    x, y, z = hits.unbind(dim=1)
    r = torch.hypot(x, y)
    eta = torch.asinh(z / r.clamp(min=1e-6))
    phi = torch.atan2(y, x)
    quantiles = hits.new_tensor([0.1, 0.5, 0.9])

    num_pairs = len(hits) * (len(hits) - 1) / 2
    pair = torch.triu(
        torch.ones(len(hits), len(hits), dtype=torch.bool, device=hits.device), 1
    )
    distance = torch.cdist(hits, hits).masked_fill(~(pair | pair.T), math.inf)
    deta = (eta[:, None] - eta[None, :]).abs()
    dphi = (phi[:, None] - phi[None, :] + math.pi) % (2 * math.pi) - math.pi
    dr = torch.hypot(deta, dphi)

    def log_fraction(close):
        # Half a pair where there is none keeps the logarithm finite.
        return torch.log10((close & pair).sum().clamp(min=0.5) / num_pairs)

    return torch.stack(
        [
            *torch.quantile(r, quantiles),
            *torch.quantile(z.abs(), quantiles[1:]),
            eta.std(),
            phi.std(),
            distance.min(dim=1).values.clamp(min=_MIN_DISTANCE).log10().mean(),
            log_fraction(deta < _DETA),
            log_fraction(dr < _DR_NARROW),
            log_fraction(dr < _DR_WIDE),
        ]
    )


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Squared Fréchet distance between Gaussian fits to the rows of ``a`` and ``b``."""
    mean_a, mean_b = a.mean(axis=0), b.mean(axis=0)
    cov_a = np.atleast_2d(np.cov(a, rowvar=False))
    cov_b = np.atleast_2d(np.cov(b, rowvar=False))
    # trace of sqrt(cov_a cov_b): the product has real, non-negative eigenvalues.
    eigenvalues = np.linalg.eigvals(cov_a @ cov_b).real.clip(min=0)
    trace = np.trace(cov_a) + np.trace(cov_b) - 2 * np.sqrt(eigenvalues).sum()
    return float(((mean_a - mean_b) ** 2).sum() + trace)


def kernel_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Unbiased squared MMD between the rows of ``a`` and ``b``.

    Uses the kernel ``(x . y / d + 1) ** 3`` of the kernel inception distance,
    so the value scatters around zero for two samples of one distribution.
    """
    dim = a.shape[1]

    def kernel(u, v):
        return (u @ v.T / dim + 1) ** 3

    k_aa, k_bb, k_ab = kernel(a, a), kernel(b, b), kernel(a, b)
    n, m = len(a), len(b)
    same_a = (k_aa.sum() - np.trace(k_aa)) / (n * (n - 1))
    same_b = (k_bb.sum() - np.trace(k_bb)) / (m * (m - 1))
    return float(same_a + same_b - 2 * k_ab.mean())


def wasserstein_1d(a: np.ndarray, b: np.ndarray, num_quantiles: int = 201) -> float:
    """Wasserstein-1 distance between two one-dimensional samples."""
    levels = (np.arange(num_quantiles) + 0.5) / num_quantiles
    return float(np.abs(np.quantile(a, levels) - np.quantile(b, levels)).mean())


def sample_distances(
    sample: np.ndarray, reference: np.ndarray, clip: float = 10.0
) -> dict[str, float]:
    """Distances between two samples of feature vectors.

    Both are standardised with the mean and standard deviation of
    ``reference``, so every feature weighs the same and the one-dimensional
    distances are in standard deviations of the reference. Standardised
    values are clipped to ``[-clip, clip]``: one feature far off (hits
    generated outside the detector, early in a training) then saturates
    instead of swamping the others.

    Args:
        sample, reference: ``(n, F)`` and ``(m, F)`` rows of
            :func:`hit_set_features`; ``n, m >= 2``.

    Returns:
        ``fd`` (:func:`frechet_distance`), ``kd`` (:func:`kernel_distance`)
        and ``w1_<feature>`` (:func:`wasserstein_1d`) for every feature.
    """
    mean, std = reference.mean(axis=0), reference.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    a = np.clip((sample - mean) / std, -clip, clip)
    b = np.clip((reference - mean) / std, -clip, clip)
    out = {"fd": frechet_distance(a, b), "kd": kernel_distance(a, b)}
    for index, name in enumerate(FEATURE_NAMES[: a.shape[1]]):
        out[f"w1_{name}"] = wasserstein_1d(a[:, index], b[:, index])
    return out
