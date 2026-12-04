"""Validation hook for SetFlow multi-task flow matching."""

from typing import Any

import torch
from scipy.optimize import linear_sum_assignment

from pimm.distributed import move_batch_to_device, unwrap_model
from pimm.engines.hooks.builder import HOOKS
from pimm.engines.hooks.default import HookBase, get_writer_step, unsharded_val_loader
from pimm.engines.hooks.eval.probes.events import rank_zero_evaluation
from pimm.models.setflow.setflow_v1m1 import TASKS
from pimm.observability import structured_logger as sl

__all__ = ["SetFlowEvaluator"]


def _chamfer(a, b):
    """Mean nearest-neighbour distance between two point sets, both ways."""
    distance = torch.cdist(a, b)
    return 0.5 * (distance.min(dim=0).values.mean() + distance.min(dim=1).values.mean())


def _nearest(a, b):
    """Mean distance from each point of ``a`` to its nearest point of ``b``."""
    return torch.cdist(a, b).min(dim=1).values.mean()


def _matched_abs_error(a, b, scale):
    """Sum over optimally matched rows of ``|a - b| * scale``, and the match count."""
    rows, cols = linear_sum_assignment(torch.cdist(a, b).cpu().numpy())
    return ((a[rows] - b[cols]).abs() * scale).sum(dim=0), len(rows)


@HOOKS.register_module()
class SetFlowEvaluator(HookBase):
    """Validate a ``SetFlow`` model: flow loss per task, plus sampled sets.

    Runs on rank 0 over the whole validation set with a fixed random seed, so
    successive evaluations see the same tasks, masks, times and noise. Each
    batch is scored once under every task. On the first ``sample_batches``
    batches the model also generates sets, which are compared to the truth in
    physical units:

    - ``val/sim_chamfer``, ``val/uncond_chamfer``: Chamfer distance between
      generated and true hits of a sample (hits given particles, and
      unconditional), in the units of ``hit_scale``.
    - ``val/sim_track_dist``, ``val/uncond_track_dist``: mean distance from a
      true hit of a context particle (``instance_particle >= 0``) to the
      nearest generated hit. Only the ``sim`` task is told about these
      particles, so it should beat the unconditional value.
    - ``val/recon_mae_<name>``: mean absolute error of the first
      ``len(particle_names)`` particle columns, after matching generated to
      true particles one to one.
    - ``val/ref_chamfer``, ``val/ref_track_dist``, ``val/ref_mae_<name>``: the
      same metrics between the truth of one sample and the truth of another. A generator that ignores
      its context scores about this; conditioning should do better.

    Publishes the negative mean task loss as the checkpoint-selection metric.

    Args:
        every_n_steps: Evaluate every this many steps; ``0`` evaluates per epoch.
        max_batches: Cap on validation batches; ``None`` uses all.
        sample_batches: Number of batches to generate sets for.
        num_steps, sampler: Passed to ``SetFlow.sample``.
        hit_scale: Per-column scale that maps normalised hits back to
            physical units (the ``scale`` of the ``Standardize`` transform).
        particle_scale: Likewise for particles.
        particle_names: Names of the leading particle columns to report.
        seed: Seed of the evaluation noise.
    """

    trainer: Any  # weak proxy to the trainer, set when the hook is registered

    def __init__(
        self,
        every_n_steps=0,
        max_batches=None,
        sample_batches=4,
        num_steps=32,
        sampler="heun",
        hit_scale=(1.0, 1.0, 1.0),
        particle_scale=(1.0, 1.0, 1.0),
        particle_names=("qopt", "eta", "phi"),
        seed=0,
    ):
        self.every_n_steps = every_n_steps
        self.max_batches = max_batches
        self.sample_batches = sample_batches
        self.num_steps = num_steps
        self.sampler = sampler
        self.hit_scale = tuple(hit_scale)
        self.particle_names = tuple(particle_names)
        self.particle_scale = tuple(particle_scale)[: len(self.particle_names)]
        self.seed = seed

    def _enabled(self):
        return self.trainer.cfg.evaluate and self.trainer.val_loader is not None

    def after_step(self):
        if not self._enabled() or self.every_n_steps <= 0:
            return
        info = self.trainer.comm_info
        if (
            info["epoch"] * info["iter_per_epoch"] + info["iter"] + 1
        ) % self.every_n_steps == 0:
            self.eval()

    def after_epoch(self):
        if self._enabled() and self.every_n_steps == 0:
            self.eval()

    def _sample_metrics(self, model, batch, generator, amp, sums, counts):
        """Accumulate metrics of generated sets for one batch into ``sums``/``counts``.

        Only the sampling runs under ``amp``: distances in millimetres need
        full float32 precision.
        """
        device = batch["feat"].device
        hit_scale = torch.tensor(self.hit_scale, device=device)
        particle_scale = torch.tensor(self.particle_scale, device=device)
        columns = len(self.particle_names)

        def split(x, offset):
            return torch.tensor_split(x.float(), offset[:-1].cpu())

        def add(key, value, count=1):
            sums[key] = sums.get(key, 0.0) + value
            counts[key] = counts.get(key, 0) + count

        true_hits = split(batch["feat"] * hit_scale, batch["offset"])
        true_particles = split(batch["particle"][:, :columns], batch["particle_offset"])
        sample_kwargs = {
            "num_steps": self.num_steps,
            "sampler": self.sampler,
            "generator": generator,
        }

        # Hits left by the particles that the ``sim`` task conditions on.
        if "instance_particle" in batch:
            owned = split(batch["instance_particle"][:, 0] >= 0, batch["offset"])
            track_hits = [true[flag.bool()] for true, flag in zip(true_hits, owned)]
        else:
            track_hits = [true[:0] for true in true_hits]

        for task in ("sim", "uncond"):
            with amp:
                generated = model.sample(batch, task, **sample_kwargs)["hit"]
            fake_hits = split(generated * hit_scale, batch["offset"])
            for true, track, fake in zip(true_hits, track_hits, fake_hits):
                if len(true) > 0:
                    add(f"{task}_chamfer", _chamfer(fake, true).item())
                if len(track) > 0:
                    add(f"{task}_track_dist", _nearest(track, fake).item())

        with amp:
            generated = model.sample(batch, "recon", **sample_kwargs)["particle"][
                :, :columns
            ]
        for true, fake in zip(
            true_particles, split(generated, batch["particle_offset"])
        ):
            if len(true) > 0:
                add("recon_mae", *_matched_abs_error(fake, true, particle_scale))

        # Reference: the truth of the next sample in the batch stands in for a prediction.
        for index in range(len(true_hits)):
            other = (index + 1) % len(true_hits)
            if other == index:
                continue
            if len(true_hits[index]) > 0 and len(true_hits[other]) > 0:
                add("ref_chamfer", _chamfer(true_hits[other], true_hits[index]).item())
            if len(track_hits[index]) > 0 and len(true_hits[other]) > 0:
                add(
                    "ref_track_dist",
                    _nearest(track_hits[index], true_hits[other]).item(),
                )
            if len(true_particles[index]) > 0 and len(true_particles[other]) > 0:
                add(
                    "ref_mae",
                    *_matched_abs_error(
                        true_particles[other], true_particles[index], particle_scale
                    ),
                )

    @torch.no_grad()
    @sl.log_trace_span("evaluation.setflow")
    @rank_zero_evaluation
    def eval(self):
        """Run validation on rank 0 and write ``val/*`` scalars."""
        sl.add_step_tag("evaluation")
        trainer = self.trainer
        trainer.logger.info(
            ">>>>>>>>>>>>>>>> Start SetFlow Validation >>>>>>>>>>>>>>>>"
        )
        model = unwrap_model(trainer.model)
        model.eval()
        device = trainer.parallel_context.device
        generator = torch.Generator(device=device).manual_seed(self.seed)
        amp = torch.autocast(
            device_type=device.type,
            enabled=bool(trainer.cfg.enable_amp),
            dtype=(
                torch.bfloat16 if trainer.cfg.amp_dtype == "bfloat16" else torch.float16
            ),
        )

        sums, counts = {}, {}
        for index, batch in enumerate(unsharded_val_loader(trainer)):
            if self.max_batches is not None and index >= self.max_batches:
                break
            batch = move_batch_to_device(batch, device)
            with amp:
                for task in TASKS:
                    loss = model(batch, task=task, generator=generator).get(
                        f"loss_{task}"
                    )
                    if loss is not None:
                        sums[f"loss_{task}"] = (
                            sums.get(f"loss_{task}", 0.0) + loss.item()
                        )
                        counts[f"loss_{task}"] = counts.get(f"loss_{task}", 0) + 1
            if index < self.sample_batches:
                self._sample_metrics(model, batch, generator, amp, sums, counts)

        metrics = {}
        for key, total in sums.items():
            if torch.is_tensor(total):  # per-column absolute errors
                for name, value in zip(
                    self.particle_names, (total / counts[key]).tolist()
                ):
                    metrics[f"{key}_{name}"] = value
            else:
                metrics[key] = total / counts[key]
        task_losses = [
            metrics[f"loss_{task}"] for task in TASKS if f"loss_{task}" in metrics
        ]
        if not task_losses:
            trainer.logger.info("SetFlow validation found no targets; skipping.")
            return
        metrics["loss"] = sum(task_losses) / len(task_losses)

        info = trainer.comm_info
        step = get_writer_step(trainer)
        for key in sorted(metrics):
            trainer.logger.info(f"val/{key}: {metrics[key]:.4f}")
            if trainer.writer is not None:
                trainer.writer.add_scalar(f"val/{key}", metrics[key], step)
        trainer.logger.info(
            "<<<<<<<<<<<<<<<<< End SetFlow Validation <<<<<<<<<<<<<<<<<"
        )
        info["current_metric_value"] = -metrics["loss"]
        info["current_metric_name"] = "neg_val_loss"
