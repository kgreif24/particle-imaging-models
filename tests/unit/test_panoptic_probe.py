import logging
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from pimm.engines.hooks.eval.probes.panoptic import (  # noqa: E402
    LinearPanopticProbe,
    PanopticProbeEvaluator,
    greedy_segment,
)
from pimm.datasets import collate_fn  # noqa: E402

DIM = 16


def _samples(num_samples, informative, seed=0):
    """Samples of 4 tracks of 6 hits plus 5 stuff hits, with per-hit features.

    Informative features put each track's hits near a random centre and the
    stuff hits near a common one; uninformative features are pure noise.
    """
    generator = torch.Generator().manual_seed(seed)
    samples = []
    for _ in range(num_samples):
        instance = torch.cat(
            [torch.arange(4).repeat_interleave(6), torch.full((5,), -1)]
        )
        instance = instance[torch.randperm(len(instance), generator=generator)]
        feat = torch.randn(len(instance), DIM, generator=generator)
        if informative:
            # Tracks move about between samples; the stuff stays put.
            centres = 4 * torch.randn(5, DIM, generator=generator)
            centres[:, 0] = 0
            centres[4] = 0
            centres[4, 0] = -6
            feat = 0.3 * feat + centres[torch.where(instance >= 0, instance, 4)]
        samples.append(
            {
                "feat": feat,
                "instance_particle": instance[:, None],
                "offset": torch.tensor([len(feat)]),
            }
        )
    return samples


class _Encoder(torch.nn.Module):
    """A model whose representation is its input features."""

    def __init__(self):
        super().__init__()
        self.layer_seen = "unset"

    def encode(self, batch, layer=None):
        self.layer_seen = layer
        return batch["feat"]


def _run(samples, **kwargs):
    loader = torch.utils.data.DataLoader(samples, batch_size=8, collate_fn=collate_fn)
    model = _Encoder().train()
    scalars = {}
    writer = SimpleNamespace(
        add_scalar=lambda key, value, step: scalars.update({key: value})
    )
    hook = PanopticProbeEvaluator(
        max_train_samples=40, max_test_samples=20, epochs=20, **kwargs
    )
    hook.trainer = SimpleNamespace(
        cfg=SimpleNamespace(enable_amp=False, amp_dtype="bfloat16", evaluate=True),
        val_loader=loader,
        model=model,
        logger=logging.getLogger("test_panoptic_probe"),
        writer=writer,
        comm_info=dict(epoch=0, iter=0, iter_per_epoch=1),
        parallel_context=SimpleNamespace(device=torch.device("cpu")),
    )
    hook.eval()
    assert model.training  # the hook leaves the model as it found it
    return scalars, hook, model


def test_probe_segments_separable_features():
    scalars, hook, _ = _run(_samples(60, informative=True), set_current_metric=True)
    keys = (
        "headline", "ari", "pq", "rq", "sq", "pq_track", "rq_track", "sq_track",
        "pq_stuff", "thing_f1", "probe_loss",
    )  # fmt: skip
    assert set(scalars) == {f"val/panoptic_probe/{key}" for key in keys}
    for key in ("headline", "ari", "pq_track", "pq_stuff", "thing_f1"):
        assert scalars[f"val/panoptic_probe/{key}"] > 0.95, key
    assert (
        hook.trainer.comm_info["current_metric_value"]
        == scalars["val/panoptic_probe/headline"]
    )


def test_probe_finds_nothing_in_noise():
    scalars, hook, model = _run(_samples(60, informative=False), layer=3)
    assert model.layer_seen == 3
    assert scalars["val/panoptic_probe/pq_track"] < 0.2
    assert scalars["val/panoptic_probe/ari"] < 0.2
    assert "current_metric_value" not in hook.trainer.comm_info


def test_repeated_evaluations_agree():
    samples = _samples(60, informative=True)
    assert _run(samples)[0] == _run(samples)[0]


def test_greedy_segment_claims_pairs_within_the_radius():
    probe = LinearPanopticProbe(2, 1)
    with torch.no_grad():
        probe.linear.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        probe.linear.bias.zero_()
        probe.radius.fill_(1.0)
    # Columns: thing logit, embedding. Two tracks at 0 and 10, one stuff hit, one lone hit.
    x = torch.tensor(
        [[2.0, 0.0], [1.0, 0.5], [3.0, 10.0], [1.5, 10.2], [-1.0, 0.0], [1.0, 20.0]]
    )
    assert greedy_segment(probe, x).tolist() == [1, 1, 0, 0, -1, 2]
    # Tracks below ``min_hits`` go to the stuff.
    assert greedy_segment(probe, x, min_hits=2).tolist() == [1, 1, 0, 0, -1, -1]
