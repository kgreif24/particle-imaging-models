import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pimm.engines.metrics.hit_sets import (  # noqa: E402
    FEATURE_NAMES,
    frechet_distance,
    hit_set_features,
    kernel_distance,
    sample_distances,
    wasserstein_1d,
)


def _features(hits):
    return dict(zip(FEATURE_NAMES, hit_set_features(hits).tolist()))


def test_features_of_one_straight_track():
    # Five hits on a ray from the origin, 100 mm apart in radius.
    radius = torch.arange(1, 6) * 100.0
    hits = torch.stack([radius, torch.zeros(5), radius], dim=1)
    features = _features(hits)

    assert features["r_q50"] == pytest.approx(300.0)
    assert features["absz_q50"] == pytest.approx(300.0)
    assert features["r_q10"] == pytest.approx(140.0)
    assert features["r_q90"] == pytest.approx(460.0)
    # One direction: no spread, and every pair is aligned.
    assert features["eta_std"] == pytest.approx(0.0, abs=1e-9)
    assert features["phi_std"] == pytest.approx(0.0, abs=1e-9)
    for name in ("pair_deta", "pair_dr_narrow", "pair_dr_wide"):
        assert features[name] == pytest.approx(0.0, abs=1e-9)
    assert features["nn_dist"] == pytest.approx(math.log10(100 * math.sqrt(2)))


def test_pair_features_count_aligned_pairs():
    # Two rays 0.1 rad apart in azimuth at one pseudorapidity, two hits on each.
    radius = torch.tensor([100.0, 200.0, 100.0, 200.0])
    phi = torch.tensor([0.0, 0.0, 0.1, 0.1])
    hits = torch.stack([radius * phi.cos(), radius * phi.sin(), radius], dim=1)
    features = _features(hits)

    assert features["pair_deta"] == pytest.approx(0.0, abs=1e-9)  # all six pairs
    assert features["pair_dr_narrow"] == pytest.approx(math.log10(2 / 6))  # same ray
    assert features["pair_dr_wide"] == pytest.approx(0.0, abs=1e-9)

    # Scattering the hits breaks the alignment.
    generator = torch.Generator().manual_seed(0)
    scattered = _features(hits + 30 * torch.randn(hits.shape, generator=generator))
    assert scattered["pair_deta"] < features["pair_deta"]

    with pytest.raises(ValueError):
        hit_set_features(hits[:1])


def test_frechet_distance_of_shifted_and_scaled_gaussians():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4000, 3))
    assert frechet_distance(a, a) == pytest.approx(0.0, abs=1e-9)
    # Same covariance, shifted mean: the squared shift.
    assert frechet_distance(a + [3.0, 0.0, 4.0], a) == pytest.approx(25.0, rel=1e-9)
    # Same mean, twice the width in every direction: sum of (2 - 1)^2 sigma^2.
    centred = a - a.mean(axis=0)
    expected = np.trace(np.cov(a, rowvar=False))
    assert frechet_distance(2 * centred, centred) == pytest.approx(expected, rel=1e-9)


def test_kernel_and_wasserstein_distances_separate_samples():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(2, 2000, 4))
    same, shifted = kernel_distance(a, b), kernel_distance(a + 1.0, b)
    assert abs(same) < 0.05 < shifted
    assert wasserstein_1d(a[:, 0] + 0.7, a[:, 0]) == pytest.approx(0.7)


def test_sample_distances_standardise_and_clip():
    rng = np.random.default_rng(2)
    reference = rng.normal(size=(500, len(FEATURE_NAMES))) * 100 + 7
    sample = reference.copy()
    sample[:, 0] += 100.0  # one standard deviation of the first feature
    out = sample_distances(sample, reference)

    assert set(out) == {"fd", "kd"} | {f"w1_{name}" for name in FEATURE_NAMES}
    width = reference[:, 0].std()
    assert out["w1_r_q10"] == pytest.approx(100.0 / width, rel=1e-6)
    assert out["w1_r_q50"] == pytest.approx(0.0, abs=1e-12)
    assert out["fd"] == pytest.approx((100.0 / width) ** 2, rel=1e-6)

    # A feature that is far off saturates at the clip.
    sample[:, 0] += 1e6
    assert sample_distances(sample, reference)["w1_r_q10"] < 12.0
