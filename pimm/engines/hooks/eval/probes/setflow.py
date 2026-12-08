"""Validation hook for SetFlow multi-task flow matching."""

import math
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from pimm.distributed import move_batch_to_device, unwrap_model
from pimm.engines.hooks.builder import HOOKS
from pimm.engines.hooks.default import HookBase, get_writer_step, unsharded_val_loader
from pimm.engines.hooks.eval.probes.events import auc, rank_zero_evaluation
from pimm.engines.metrics.hit_sets import hit_set_features, sample_distances
from pimm.models.setflow.geometry import (
    nearest_sensors,
    project_to_sensor,
    sensor_starts,
)
from pimm.models.setflow.setflow_v1m1 import TASKS
from pimm.models.utils import offset2batch
from pimm.observability import structured_logger as sl

__all__ = ["SetFlowEvaluator"]


def _chamfer(a, b):
    """Mean nearest-neighbour distance between two point sets, both ways."""
    distance = torch.cdist(a, b)
    return 0.5 * (distance.min(dim=0).values.mean() + distance.min(dim=1).values.mean())


def _nearest(a, b):
    """Mean distance from each point of ``a`` to its nearest point of ``b``."""
    return torch.cdist(a, b).min(dim=1).values.mean()


def _shared_fraction(a, b):
    """Fraction of the labels ``a`` that ``b`` also holds, counted with multiplicity."""
    size = int(max(a.max(), b.max())) + 1
    shared = torch.minimum(
        torch.bincount(a, minlength=size), torch.bincount(b, minlength=size)
    )
    return shared.sum().item() / len(a)


def _match(a, b, columns):
    """One-to-one match of the rows of ``a`` and ``b`` on their first ``columns`` columns.

    Returns the matched row numbers of ``a`` and of ``b``.
    """
    cost = torch.cdist(a[:, :columns], b[:, :columns])
    return linear_sum_assignment(cost.cpu().numpy())


def _features(hit_sets):
    """Summary features of the hit sets that have at least two hits."""
    return [hit_set_features(hits) for hits in hit_sets if len(hits) >= 2]


@HOOKS.register_module()
class SetFlowEvaluator(HookBase):
    """Validate a ``SetFlow`` model: flow loss per task, plus sampled sets.

    Runs on rank 0 over the whole validation set with a fixed random seed, so
    successive evaluations see the same tasks, masks, times and noise. Each
    batch is scored once under every task:

    - ``val/loss_<task>``: flow loss of the task (``recon`` is the loss of the
      particles, the other three are losses of hits); ``val/loss`` is their mean.
    - ``val/loss_recon_<group>``: the ``recon`` loss of the particle columns
      of each group in ``particle_groups`` alone.
    - ``val/loss_species``: the model's ``species_loss`` under ``recon``
      (``SetFlow-v1m3``).

    On the first ``sample_batches`` batches the model also generates sets,
    which are compared to the truth in physical units:

    - ``val/sim_chamfer``, ``val/uncond_chamfer``: Chamfer distance between
      generated and true hits of a sample (hits given particles, and
      unconditional), in the units of ``hit_scale``.
    - ``val/sim_track_dist``, ``val/uncond_track_dist``: mean distance from a
      true hit of a context particle (``instance_particle >= 0``) to the
      nearest generated hit. Only the ``sim`` task is told about these
      particles, so it should beat the unconditional value.
    - ``val/recon_mae_<name>``, ``val/recon_med_<name>``: mean and median
      absolute error of the first ``len(particle_names)`` particle columns,
      after matching generated to true particles one to one.
      ``val/recon_mae_<group>`` is the mean over the columns of a group.
    - ``val/recon_row_mae_<name>``, ``val/recon_row_med_<name>``,
      ``val/recon_row_match``: for a model that orders its particles
      (``particle_order``), the same errors without the matching: generated
      particle ``k`` against the true particle whose rank it was given. And
      the fraction of generated particles that the matching pairs with that
      true particle.
    - ``val/recon_pid_acc``, ``val/recon_pid_macro_recall``,
      ``val/recon_pid_auc_<name>``: for a model whose ``sample`` returns
      species logits (``particle_species``, see ``SetFlow-v1m3``) and a batch
      with the labels (``ParticleSpecies``), the species the model assigns to
      the generated particles against that of the true particles matched to
      them. Accuracy, recall averaged over the species present, and for every
      species in ``pid_names`` the ROC AUC of its probability against the
      rest (0.5 is no separation). ``val/ref_pid_acc`` is the share of the
      most common species: the accuracy of always answering it.
    - ``val/pid_acc``, ``val/pid_macro_recall``, ``val/pid_auc_<name>``: the
      same for the true particles, from ``model.classify`` if the model has
      it: identification alone, without having to find the track first. The
      true track parameters are an input here, and the species correlates
      with them, so this is an upper reference for ``recon_pid_*`` and not
      a measure of what the hits alone tell.
    - ``val/ref_chamfer``, ``val/ref_track_dist``, ``val/ref_mae_<name>``, ...:
      the same metrics between the truth of one sample and the truth of
      another. A generator that ignores its context scores about this;
      conditioning should do better.
    - ``val/sim_fd``, ``val/sim_kd``, ``val/uncond_fd``, ``val/uncond_kd``:
      Fréchet and kernel distance between the summary features
      (``pimm/engines/metrics/hit_sets.py``) of the generated hit sets and
      those of the true hit sets of the validation samples that no set was
      generated for. ``val/ref_fd`` and ``val/ref_kd`` compare the true hit
      sets of the generated-for samples with the same reference: the value of
      a perfect generator at this sample size. ``val/features/<task>_w1_<feature>``
      is the distance of each feature alone, in standard deviations. These
      need validation batches beyond the sampled ones.

    When the batch lists the detector's sensors (``sensor``, ``sensor_offset``
    and ``hit_sensor``, see ``SensorSurfaces``), the generated hits are also
    compared with the sensors, for both ``sim`` and ``uncond``:

    - ``val/<task>_surface_dist``: mean distance from a generated hit to the
      nearest sensor. ``val/<task>_on_surface``: fraction of generated hits
      within ``surface_tolerance`` of a sensor. ``val/truth_surface_dist`` is
      the distance for the true hits (zero if the sensor list is right).
    - ``val/<task>_sensor_match``: fraction of the true hits whose sensor
      also received a generated hit, counted with multiplicity, when every
      generated hit is assigned to its nearest sensor.
      ``val/<task>_layer_match`` is the same per detector layer (it needs
      ``sensor_layer``), with ``val/ref_layer_match`` as its reference.
    - ``val/<task>_snap_chamfer``, ``val/<task>_snap_track_dist``: the
      Chamfer and track distances after moving every generated hit onto its
      nearest sensor.

    Every metric is written to the log; ``log_keys`` chooses the ones that
    also go to the writer (TensorBoard, Weights & Biases). Publishes the
    negative mean task loss as the checkpoint-selection metric.

    Args:
        every_n_steps: Evaluate every this many steps; ``0`` evaluates per epoch.
        max_batches: Cap on validation batches; ``None`` uses all.
        sample_batches: Number of batches to generate sets for.
        sample_events: Generate sets for the batches that start within the
            first this many samples instead, which does not depend on the
            validation batch size (and so on the number of GPUs).
        num_steps, sampler: Passed to ``SetFlow.sample``.
        hit_scale: Per-column scale that maps normalised hits back to
            physical units (the ``scale`` of the ``Standardize`` transform).
        particle_scale: Likewise for particles.
        particle_names: Names of the leading particle columns to report.
        match_columns: Number of leading particle columns that generated and
            true particles are matched on; ``None`` uses all reported ones.
        pid_names: Names of the species classes, in the order of their labels.
        particle_groups: ``{name: (start, stop)}`` ranges of particle columns
            that get a loss and an error of their own, e.g. the vertex.
        log_keys: Metrics to send to the writer, named without ``val/``;
            ``None`` sends all.
        surface_tolerance: Distance, in the units of ``hit_scale``, below which
            a generated hit counts as lying on a sensor.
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
        surface_tolerance=1.0,
        seed=0,
        sample_events=None,
        match_columns=None,
        pid_names=(),
        particle_groups=None,
        log_keys=None,
    ):
        self.every_n_steps = every_n_steps
        self.max_batches = max_batches
        self.sample_batches = sample_batches
        self.sample_events = sample_events
        self.pid_names = tuple(pid_names)
        self.particle_groups = dict(particle_groups or {})
        self.log_keys = None if log_keys is None else frozenset(log_keys)
        self.match_columns = (
            len(particle_names) if match_columns is None else int(match_columns)
        )
        self.num_steps = num_steps
        self.sampler = sampler
        self.hit_scale = tuple(hit_scale)
        self.particle_names = tuple(particle_names)
        self.particle_scale = tuple(particle_scale)[: len(self.particle_names)]
        self.surface_tolerance = surface_tolerance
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

    @staticmethod
    def _nearest_sensor(points, batch, hit_scale):
        """Row of ``batch["sensor"]`` nearest to each point, and the distance to it."""
        index, distance = nearest_sensors(
            points.float(),
            offset2batch(batch["offset"].long()),
            batch["sensor"].float(),
            batch["sensor_offset"],
            hit_scale,
        )
        return index[:, 0], distance[:, 0]

    def _sample_metrics(
        self, model, batch, generator, amp, sums, counts, pairs, features
    ):
        """Accumulate metrics of generated sets for one batch into ``sums``/``counts``.

        Matched (generated, true) particles are appended to ``pairs`` and the
        summary features of the generated hit sets to ``features``. Only the
        sampling runs under ``amp``: distances in millimetres need full
        float32 precision.
        """
        device = batch["feat"].device
        hit_scale = torch.tensor(self.hit_scale, device=device)

        def split(x, offset):
            if x.is_floating_point():
                x = x.float()
            return torch.tensor_split(x, offset[:-1].cpu())

        def add(key, value, count=1):
            sums[key] = sums.get(key, 0.0) + value
            counts[key] = counts.get(key, 0) + count

        true_hits = split(batch["feat"] * hit_scale, batch["offset"])
        true_particles = split(batch["particle"], batch["particle_offset"])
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

        # Sensors of the detector, if the batch lists them.
        sensor = batch["sensor"].float() if "sensor" in batch else None
        true_sensor, sensor_layer = [], None
        if sensor is not None:
            hit_batch = offset2batch(batch["offset"].long())
            starts, _ = sensor_starts(batch["sensor_offset"])
            _, distance = self._nearest_sensor(batch["feat"], batch, hit_scale)
            add("truth_surface_dist", distance.mean().item())
            local = batch["hit_sensor"].reshape(-1).long()
            # Hits on an unlisted sensor get a label of their own.
            true_sensor = split(
                torch.where(local >= 0, local + starts[hit_batch], len(sensor)),
                batch["offset"],
            )
            if "sensor_layer" in batch:
                sensor_layer = batch["sensor_layer"].reshape(-1).long()

        for task in ("sim", "uncond"):
            with amp:
                generated = model.sample(batch, task, **sample_kwargs)["hit"]
            fake_hits = split(generated * hit_scale, batch["offset"])
            features.setdefault(task, []).extend(_features(fake_hits))
            for true, track, fake in zip(true_hits, track_hits, fake_hits):
                if len(true) > 0:
                    add(f"{task}_chamfer", _chamfer(fake, true).item())
                if len(track) > 0:
                    add(f"{task}_track_dist", _nearest(track, fake).item())
            if sensor is None:
                continue
            index, distance = self._nearest_sensor(generated, batch, hit_scale)
            snapped = project_to_sensor(generated.float(), sensor[index]) * hit_scale
            rows = zip(
                true_hits,
                track_hits,
                split(snapped, batch["offset"]),
                split(distance, batch["offset"]),
                split(index, batch["offset"]),
                true_sensor,
            )
            for true, track, snap, dist, fake_sensor, real_sensor in rows:
                if len(true) == 0:
                    continue
                add(f"{task}_surface_dist", dist.mean().item())
                add(
                    f"{task}_on_surface",
                    (dist < self.surface_tolerance).float().mean().item(),
                )
                add(f"{task}_snap_chamfer", _chamfer(snap, true).item())
                if len(track) > 0:
                    add(f"{task}_snap_track_dist", _nearest(track, snap).item())
                add(f"{task}_sensor_match", _shared_fraction(real_sensor, fake_sensor))
                if sensor_layer is not None:
                    unlisted = real_sensor >= len(sensor)
                    real_layer = sensor_layer[real_sensor.clamp(max=len(sensor) - 1)]
                    real_layer = torch.where(unlisted, -1, real_layer) + 1
                    add(
                        f"{task}_layer_match",
                        _shared_fraction(real_layer, sensor_layer[fake_sensor] + 1),
                    )

        with amp:
            out = model.sample(batch, "recon", **sample_kwargs)
        fake_particles = split(out["particle"], batch["particle_offset"])
        species = None
        if "particle_species" in out and "particle_species" in batch:
            species = (
                split(out["particle_species"], batch["particle_offset"]),
                split(batch["particle_species"], batch["particle_offset"]),
            )
        for index, (true, fake) in enumerate(zip(true_particles, fake_particles)):
            if len(true) == 0:
                continue
            rows, cols = _match(fake, true, self.match_columns)
            pairs.setdefault("recon", []).append((fake[rows], true[cols]))
            if getattr(model, "particle_order", None) is not None:
                # Row k was generated with the rank of true particle k.
                pairs.setdefault("recon_row", []).append((fake, true))
                add("recon_row_match", float((rows == cols).sum()), len(rows))
            if species is not None:
                pairs.setdefault("recon_pid", []).append(
                    (species[0][index][rows], species[1][index][cols])
                )
        if species is not None and callable(getattr(model, "classify", None)):
            with amp:
                logits = model.classify(batch, generator=generator)
            pairs.setdefault("pid", []).append((logits, batch["particle_species"]))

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
            if (
                sensor_layer is not None
                and len(true_hits[index]) > 0
                and len(true_hits[other]) > 0
            ):
                layers = [
                    sensor_layer[true_sensor[i].clamp(max=len(sensor_layer) - 1)]
                    for i in (index, other)
                ]
                add("ref_layer_match", _shared_fraction(*layers))
            if len(true_particles[index]) > 0 and len(true_particles[other]) > 0:
                rows, cols = _match(
                    true_particles[other], true_particles[index], self.match_columns
                )
                pairs.setdefault("ref", []).append(
                    (true_particles[other][rows], true_particles[index][cols])
                )

    def _losses(self, task, out):
        """Validation losses of one batch under ``task``, from the model's output."""
        if f"loss_{task}" not in out:  # no targets in this batch
            return {}
        losses = {f"loss_{task}": out[f"loss_{task}"].item()}
        if task == "recon":
            if "species_loss" in out:
                losses["loss_species"] = out["species_loss"].item()
            if "particle_column_loss" in out:
                columns = out["particle_column_loss"]
                for name, (start, stop) in self.particle_groups.items():
                    losses[f"loss_recon_{name}"] = columns[start:stop].mean().item()
        return losses

    def _particle_metrics(self, prefix, pairs):
        """Errors of matched ``(predicted, true)`` particles, as ``<prefix>_*`` metrics."""
        predicted = torch.cat([pair[0] for pair in pairs]).float().cpu()
        true = torch.cat([pair[1] for pair in pairs]).float().cpu()
        columns = len(self.particle_names)
        scale = torch.tensor(self.particle_scale)
        error = (predicted[:, :columns] - true[:, :columns]).abs() * scale
        metrics = {}
        for index, name in enumerate(self.particle_names):
            metrics[f"{prefix}_mae_{name}"] = error[:, index].mean().item()
            metrics[f"{prefix}_med_{name}"] = error[:, index].median().item()
        for name, (start, stop) in self.particle_groups.items():
            metrics[f"{prefix}_mae_{name}"] = error[:, start:stop].mean().item()
        return metrics

    def _species_metrics(self, prefix, pairs):
        """``<prefix>_*`` metrics from ``(logits, true species)`` of particles."""
        logits = torch.cat([pair[0] for pair in pairs]).float().cpu()
        label = torch.cat([pair[1] for pair in pairs]).reshape(-1).cpu().numpy()
        probability = logits.softmax(dim=1).numpy()
        right = probability.argmax(axis=1) == label
        metrics = {
            f"{prefix}_acc": float(right.mean()),
            f"{prefix}_macro_recall": float(
                np.mean([right[label == index].mean() for index in np.unique(label)])
            ),
            "ref_pid_acc": float(np.bincount(label).max() / len(label)),
        }
        for index, name in enumerate(self.pid_names):
            metrics[f"{prefix}_auc_{name}"] = auc(probability[:, index], label == index)
        return metrics

    def _generation_metrics(self, features):
        """Distances between the summary features of generated and true hit sets."""
        if not any(task in features for task in ("sim", "uncond")):
            return {}
        if len(features.get("held_out", [])) < 2:
            self.trainer.logger.info(
                "SetFlow validation: no batches beyond the sampled ones, "
                "skipping the feature distances of the generated hit sets."
            )
            return {}

        def rows(key):
            return torch.stack(features[key]).cpu().numpy()

        reference = rows("held_out")
        metrics = {}
        for key in ("sim", "uncond", "ref"):
            if len(features.get(key, [])) < 2:
                continue
            for name, value in sample_distances(rows(key), reference).items():
                group = "features/" if name.startswith("w1_") else ""
                metrics[f"{group}{key}_{name}"] = value
        return metrics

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

        sums, counts, pairs, features = {}, {}, {}, {}
        hit_scale = torch.tensor(self.hit_scale, device=device)
        seen = 0
        for index, batch in enumerate(unsharded_val_loader(trainer)):
            if self.max_batches is not None and index >= self.max_batches:
                break
            batch = move_batch_to_device(batch, device)
            if self.sample_events is None:
                sample = index < self.sample_batches
            else:
                sample = seen < self.sample_events
            seen += len(batch["offset"])
            with amp:
                for task in TASKS:
                    out = model(batch, task=task, generator=generator)
                    for key, value in self._losses(task, out).items():
                        sums[key] = sums.get(key, 0.0) + value
                        counts[key] = counts.get(key, 0) + 1
            if sample:
                self._sample_metrics(
                    model, batch, generator, amp, sums, counts, pairs, features
                )
            # True hit sets; those no set was generated for are the reference
            # of the feature distances.
            true_hits = torch.tensor_split(
                batch["feat"].float() * hit_scale, batch["offset"][:-1].cpu()
            )
            features.setdefault("ref" if sample else "held_out", []).extend(
                _features(true_hits)
            )

        metrics = {key: total / counts[key] for key, total in sums.items()}
        for prefix in ("recon", "recon_row", "ref"):
            if prefix in pairs:
                metrics.update(self._particle_metrics(prefix, pairs[prefix]))
        for prefix in ("recon_pid", "pid"):
            if prefix in pairs:
                metrics.update(self._species_metrics(prefix, pairs[prefix]))
        metrics.update(self._generation_metrics(features))
        metrics = {key: value for key, value in metrics.items() if math.isfinite(value)}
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
            if trainer.writer is not None and (
                self.log_keys is None or key in self.log_keys
            ):
                trainer.writer.add_scalar(f"val/{key}", metrics[key], step)
        if self.log_keys is not None and not self.log_keys <= set(metrics):
            trainer.logger.warning(
                f"SetFlow validation: no value for {sorted(self.log_keys - set(metrics))}"
            )
        trainer.logger.info(
            "<<<<<<<<<<<<<<<<< End SetFlow Validation <<<<<<<<<<<<<<<<<"
        )
        info["current_metric_value"] = -metrics["loss"]
        info["current_metric_name"] = "neg_val_loss"
