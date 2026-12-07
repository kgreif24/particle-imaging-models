"""Linear panoptic-segmentation probe of frozen per-hit features.

A probe of how well a representation separates tracks: on top of the frozen
features of a model's ``encode()``, one linear layer is trained per learning
rate to give every hit

- a *thing* logit: does the hit belong to a reconstructable track (a "thing",
  ``instance >= 0``) or to the background (the "stuff", ``instance < 0``)?
- a track embedding ``e``: two hits belong to the same track with probability
  ``sigmoid(b - |e_i - e_j|^2)``, with one learned scalar ``b``.

Both outputs are linear in the features, so the probe can only read out what
the representation already makes linearly accessible. A test sample is
segmented greedily: the unassigned thing hit with the largest thing logit
seeds a track and claims every unassigned thing hit the probe pairs with it
(``|e_i - e_seed|^2 < b``), until no thing hits are left. The segmentation is
scored with the panoptic metrics of the Panda evaluators
(``pimm/engines/metrics/panoptic.py``): all-hit ARI and panoptic quality with
the stuff hits as one segment of their own class.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from pimm.distributed import move_batch_to_device, unwrap_model
from pimm.engines.hooks.builder import HOOKS
from pimm.engines.hooks.default import HookBase, get_writer_step, unsharded_val_loader
from pimm.engines.hooks.eval.probes.events import rank_zero_evaluation
from pimm.engines.metrics.panoptic import event_row, summarize_rows
from pimm.observability import structured_logger as sl

__all__ = ["LinearPanopticProbe", "PanopticProbeEvaluator", "greedy_segment"]

# Classes of the panoptic metrics: every track is class 0, the stuff is class 1.
_TRACK, _STUFF = 0, 1


class LinearPanopticProbe(nn.Module):
    """One linear map from a feature to a thing logit and a track embedding.

    Args:
        in_dim: Feature width.
        embed_dim: Width of the track embedding.
    """

    def __init__(self, in_dim: int, embed_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, 1 + embed_dim)
        # Unit-variance inputs give O(1) squared distances between embeddings.
        nn.init.normal_(self.linear.weight, std=(in_dim * embed_dim) ** -0.5)
        nn.init.zeros_(self.linear.bias)
        # Same-track pairs are those with squared embedding distance below ``radius``.
        self.radius = nn.Parameter(torch.ones(()))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Thing logits ``(...,)`` and embeddings ``(..., embed_dim)`` of features ``x``."""
        out = self.linear(x)
        return out[..., 0], out[..., 1:]

    def pair_logits(self, embedding: torch.Tensor) -> torch.Tensor:
        """Same-track logits ``(B, L, L)`` between all hits of padded ``(B, L, D)`` samples."""
        sq = embedding.pow(2).sum(-1)
        distance = (
            sq[:, :, None] + sq[:, None, :] - 2 * embedding @ embedding.transpose(1, 2)
        )
        return self.radius - distance.clamp(min=0)

    def loss(
        self, x: torch.Tensor, instance: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        """Probe loss on padded samples.

        The thing/stuff cross-entropy over all hits plus a pair cross-entropy
        over the pairs of distinct thing hits of each sample, in which
        same-track and different-track pairs weigh one half each.

        Args:
            x: ``(B, L, C)`` features.
            instance: ``(B, L)`` truth track per hit, ``-1`` for stuff.
            valid: ``(B, L)`` false on padding.
        """
        thing_logit, embedding = self(x)
        thing = (instance >= 0) & valid
        thing_loss = F.binary_cross_entropy_with_logits(
            thing_logit[valid], thing[valid].float()
        )
        pairs = thing[:, :, None] & thing[:, None, :]
        pairs &= ~torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
        same = instance[:, :, None] == instance[:, None, :]
        logits = self.pair_logits(embedding)
        pair_loss = logits.new_zeros(())
        for group, label in ((same, 1.0), (~same, 0.0)):
            chosen = pairs & group
            if chosen.any():
                target = torch.full_like(logits[chosen], label)
                pair_loss = pair_loss + 0.5 * F.binary_cross_entropy_with_logits(
                    logits[chosen], target
                )
        return thing_loss + pair_loss


@torch.no_grad()
def greedy_segment(
    probe: LinearPanopticProbe, x: torch.Tensor, min_hits: int = 1
) -> torch.Tensor:
    """Segment one sample's hits into tracks and stuff with a trained probe.

    Args:
        probe: The trained probe.
        x: ``(N, C)`` features of the sample's hits.
        min_hits: Tracks with fewer hits than this are returned to the stuff.

    Returns:
        ``(N,)`` int64 track ids ``0, 1, ...``, and ``-1`` for stuff hits.
    """
    thing_logit, embedding = probe(x)
    label = torch.full((len(x),), -1, dtype=torch.long, device=x.device)
    free = thing_logit > 0
    radius = probe.radius
    next_id = 0
    while free.any():
        seed = int(torch.where(free, thing_logit, -torch.inf).argmax())
        members = free & ((embedding - embedding[seed]).pow(2).sum(-1) < radius)
        members[seed] = True
        free &= ~members
        if int(members.sum()) >= min_hits:
            label[members] = next_id
            next_id += 1
    return label


@HOOKS.register_module()
class PanopticProbeEvaluator(HookBase):
    """Fit and score a linear panoptic-segmentation probe on frozen hit features.

    Runs on rank 0 over the start of the validation set: the features of the
    first ``max_train_samples`` samples, from ``model.encode(batch)``, train
    the probes and those of the next ``max_test_samples`` samples score them.
    One :class:`LinearPanopticProbe` is trained per entry of
    ``learning_rates`` (AdamW, features standardised with the training
    statistics), on all but ``held_out_fraction`` of the training samples; the
    one with the lowest loss on the held-out rest is scored. The test samples
    are only scored, and all randomness is seeded, so repeated evaluations of
    the same model agree.

    Writes ``<prefix>/<key>`` scalars:

    - ``headline``: harmonic mean of ``ari`` and ``pq`` (the Panda selection metric).
    - ``ari``: mean over samples of the adjusted Rand index over all hits, the
      stuff counting as one cluster.
    - ``pq``, ``rq``, ``sq``: panoptic, recognition and segmentation quality,
      macro-averaged over the track class and the stuff segment, from counts
      pooled over the test samples. A predicted track matches a true one at
      IoU > ``iou_threshold``.
    - ``pq_track``, ``rq_track``, ``sq_track``: the same for tracks alone;
      ``rq_track`` is the F1 score of track finding.
    - ``pq_stuff``: the stuff segment's PQ.
    - ``thing_f1``: F1 score of the thing/stuff decision per hit, tracks positive.
    - ``probe_loss``: held-out loss of the chosen probe.

    Args:
        every_n_steps: Evaluate every this many steps; ``0`` evaluates per epoch.
        max_train_samples: Validation samples whose features train the probe.
        max_test_samples: The following samples, on which it is scored.
        instance_key: Batch key of the truth track of each ``feat`` row,
            ``(N,)`` or ``(N, 1)``, ``-1`` for stuff.
        layer: Passed to ``model.encode`` as ``layer`` unless ``None``.
        embed_dim: Width of the track embedding.
        learning_rates: One probe is trained per learning rate.
        epochs: Passes over the probe's training samples.
        batch_samples: Samples per probe optimizer step.
        weight_decay: AdamW weight decay of the probe.
        held_out_fraction: Fraction of training samples used to choose the probe.
        min_hits: Predicted tracks with fewer hits go to the stuff.
        iou_threshold: Matching IoU of the panoptic quality.
        prefix: Writer prefix of the scalars.
        log_keys: Scalars to send to the writer; ``None`` sends all. The log
            gets every scalar.
        set_current_metric: Publish ``headline`` as the checkpoint-selection metric.
        seed: Seed of the probe initialisation, data order and held-out split.
    """

    trainer: Any

    def __init__(
        self,
        every_n_steps: int = 0,
        max_train_samples: int = 512,
        max_test_samples: int = 512,
        instance_key: str = "instance_particle",
        layer: int | None = None,
        embed_dim: int = 32,
        learning_rates: Sequence[float] = (1e-3, 3e-3, 1e-2, 3e-2),
        epochs: int = 30,
        batch_samples: int = 16,
        weight_decay: float = 0.0,
        held_out_fraction: float = 0.2,
        min_hits: int = 3,
        iou_threshold: float = 0.5,
        prefix: str = "val/panoptic_probe",
        set_current_metric: bool = False,
        seed: int = 0,
        log_keys: Sequence[str] | None = None,
    ) -> None:
        self.every_n_steps = int(every_n_steps)
        self.max_train_samples = int(max_train_samples)
        self.max_test_samples = int(max_test_samples)
        self.instance_key = instance_key
        self.layer = layer
        self.embed_dim = int(embed_dim)
        self.learning_rates = tuple(float(lr) for lr in learning_rates)
        self.epochs = int(epochs)
        self.batch_samples = int(batch_samples)
        self.weight_decay = float(weight_decay)
        self.held_out_fraction = float(held_out_fraction)
        self.min_hits = int(min_hits)
        self.iou_threshold = float(iou_threshold)
        self.prefix = prefix
        self.set_current_metric = bool(set_current_metric)
        self.seed = int(seed)
        self.log_keys = None if log_keys is None else frozenset(log_keys)

    def _enabled(self) -> bool:
        return bool(self.trainer.cfg.evaluate) and self.trainer.val_loader is not None

    def after_step(self) -> None:
        if not self._enabled() or self.every_n_steps <= 0:
            return
        info = self.trainer.comm_info
        step = info["epoch"] * info["iter_per_epoch"] + info["iter"] + 1
        if step % self.every_n_steps == 0:
            self.eval()

    def after_epoch(self) -> None:
        if self._enabled() and self.every_n_steps == 0:
            self.eval()

    # ------------------------------------------------------------ features

    def _collect(self, model, device, amp):
        """Per-sample features and truth tracks of the first validation samples."""
        needed = self.max_train_samples + self.max_test_samples
        kwargs = {} if self.layer is None else {"layer": self.layer}
        features, instances = [], []
        for batch in unsharded_val_loader(self.trainer):
            batch = move_batch_to_device(batch, device)
            with torch.no_grad(), amp:
                feat = model.encode(batch, **kwargs)
            feat = feat.float()
            instance = batch[self.instance_key].reshape(-1).long()
            cuts = batch["offset"][:-1].cpu()
            features += torch.tensor_split(feat, cuts)
            instances += torch.tensor_split(instance, cuts)
            if len(features) >= needed:
                break
        return features[:needed], instances[:needed]

    # -------------------------------------------------------------- probes

    def _batches(self, features, instances, order):
        """Padded ``(x, instance, valid)`` minibatches in the given sample order."""
        for start in range(0, len(order), self.batch_samples):
            chosen = order[start : start + self.batch_samples].tolist()
            x = pad_sequence([features[i] for i in chosen], batch_first=True)
            instance = pad_sequence(
                [instances[i] for i in chosen], batch_first=True, padding_value=-1
            )
            valid = pad_sequence(
                [torch.ones(len(features[i]), dtype=torch.bool) for i in chosen],
                batch_first=True,
            ).to(x.device)
            yield x, instance, valid

    def _fit(self, features, instances, device):
        """Train one probe per learning rate; return the best and its held-out loss."""
        generator = torch.Generator().manual_seed(self.seed)
        order = torch.randperm(len(features), generator=generator)
        held = max(1, int(len(features) * self.held_out_fraction))
        held_out, fit = order[:held], order[held:]
        if len(fit) == 0:
            raise ValueError("The panoptic probe needs at least two training samples")

        in_dim = features[0].shape[1]
        # Seed the probe initialisation without moving the trainer's global RNG.
        with torch.random.fork_rng(devices=[]):
            probes = []
            for _ in self.learning_rates:
                torch.manual_seed(self.seed)
                probes.append(LinearPanopticProbe(in_dim, self.embed_dim).to(device))
        optimizer = torch.optim.AdamW(
            [
                {"params": probe.parameters(), "lr": lr}
                for probe, lr in zip(probes, self.learning_rates)
            ],
            weight_decay=self.weight_decay,
        )
        with torch.enable_grad():
            for _ in range(self.epochs):
                shuffled = fit[torch.randperm(len(fit), generator=generator)]
                for x, instance, valid in self._batches(features, instances, shuffled):
                    optimizer.zero_grad(set_to_none=True)
                    loss = torch.stack(
                        [probe.loss(x, instance, valid) for probe in probes]
                    )
                    loss.sum().backward()
                    optimizer.step()

        losses = torch.zeros(len(probes))
        with torch.no_grad():
            for x, instance, valid in self._batches(features, instances, held_out):
                for index, probe in enumerate(probes):
                    losses[index] += probe.loss(x, instance, valid).item() * len(x)
        losses /= len(held_out)
        best = int(losses.argmin())
        for lr, value in zip(self.learning_rates, losses.tolist()):
            self.trainer.logger.info(
                f"Panoptic probe lr={lr:g}: held-out loss {value:.4f}"
            )
        return probes[best], float(losses[best]), self.learning_rates[best]

    # ------------------------------------------------------------- metrics

    def _score(self, probe, features, instances):
        """Panoptic metrics of the probe's segmentation of the test samples."""
        rows, thing_counts = [], np.zeros(
            3
        )  # true positive, false positive, false negative
        for x, truth in zip(features, instances):
            predicted = greedy_segment(probe, x, self.min_hits).cpu().numpy()
            truth = truth.cpu().numpy()
            gt_stuff, pred_stuff = truth < 0, predicted < 0
            rows.append(
                event_row(
                    truth,
                    np.full_like(truth, _TRACK),
                    predicted,
                    np.full_like(predicted, _TRACK),
                    gt_stuff,
                    pred_stuff,
                    num_classes=1,
                    noise_class=_STUFF,
                    iou_threshold=self.iou_threshold,
                )
            )
            thing_counts += [
                np.sum(~gt_stuff & ~pred_stuff),
                np.sum(gt_stuff & ~pred_stuff),
                np.sum(~gt_stuff & pred_stuff),
            ]

        summary = summarize_rows(rows, num_classes=1, noise_class=_STUFF)
        metrics = {key: summary[key] for key in ("headline", "ari")}
        metrics.update(pq=summary["pid_pq"], rq=summary["pid_rq"], sq=summary["pid_sq"])
        totals = {
            field: np.sum([row[f"pid_pq_{field}"] for row in rows], axis=0)
            for field in ("truth", "prediction", "true_positive", "iou_sum")
        }
        for name, index in (("track", _TRACK), ("stuff", _STUFF)):
            tp, iou = totals["true_positive"][index], totals["iou_sum"][index]
            denominator = 0.5 * (totals["truth"][index] + totals["prediction"][index])
            metrics[f"pq_{name}"] = iou / denominator if denominator else 0.0
            if name == "track":
                metrics["rq_track"] = tp / denominator if denominator else 0.0
                metrics["sq_track"] = iou / tp if tp else 0.0
        tp, fp, fn = thing_counts
        metrics["thing_f1"] = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        return {key: float(value) for key, value in metrics.items()}

    # ---------------------------------------------------------------- eval

    @torch.no_grad()
    @sl.log_trace_span("evaluation.panoptic_probe")
    @rank_zero_evaluation
    def eval(self) -> None:
        """Fit the probe on rank 0 and write ``<prefix>/*`` scalars."""
        sl.add_step_tag("evaluation")
        trainer = self.trainer
        trainer.logger.info(">>>>>>>>>>>>>>>> Start Panoptic Probe >>>>>>>>>>>>>>>>")
        model = unwrap_model(trainer.model)
        if not callable(getattr(model, "encode", None)):
            raise TypeError(
                f"{type(model).__name__} has no encode() for the panoptic probe"
            )
        model.eval()
        device = trainer.parallel_context.device
        amp = torch.autocast(
            device_type=device.type,
            enabled=bool(trainer.cfg.enable_amp),
            dtype=(
                torch.bfloat16 if trainer.cfg.amp_dtype == "bfloat16" else torch.float16
            ),
        )
        features, instances = self._collect(model, device, amp)
        if len(features) <= self.max_train_samples:
            trainer.logger.info(
                f"Panoptic probe: only {len(features)} validation samples, need more than "
                f"{self.max_train_samples}; skipping."
            )
            return

        # Standardise with the training statistics.
        train = torch.cat(features[: self.max_train_samples])
        mean, std = train.mean(dim=0), train.std(dim=0).clamp(min=1e-6)
        features = [(x - mean) / std for x in features]

        train_x = features[: self.max_train_samples]
        train_y = instances[: self.max_train_samples]
        probe, loss, lr = self._fit(train_x, train_y, device)
        metrics = self._score(
            probe,
            features[self.max_train_samples :],
            instances[self.max_train_samples :],
        )
        metrics["probe_loss"] = loss
        trainer.logger.info(
            f"Panoptic probe: lr={lr:g}, {len(train_x)} train / "
            f"{len(features) - len(train_x)} test samples"
        )

        step = get_writer_step(trainer)
        for key in sorted(metrics):
            trainer.logger.info(f"{self.prefix}/{key}: {metrics[key]:.4f}")
            if trainer.writer is not None and (
                self.log_keys is None or key in self.log_keys
            ):
                trainer.writer.add_scalar(f"{self.prefix}/{key}", metrics[key], step)
        trainer.logger.info("<<<<<<<<<<<<<<<<< End Panoptic Probe <<<<<<<<<<<<<<<<<")
        if self.set_current_metric:
            trainer.comm_info["current_metric_value"] = metrics["headline"]
            trainer.comm_info["current_metric_name"] = "panoptic_probe_headline"
