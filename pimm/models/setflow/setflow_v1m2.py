"""SetFlow-v1m2: SetFlow that can use the detector geometry as an input.

Real hits lie on thin sensors, a set of small flat patches inside the detector
volume. ``SetFlow-v1m1`` regresses a velocity for every noisy hit, and a
network of finite precision leaves its hits scattered around the sensors. This
model adds three independent options, all off by default (which gives
``SetFlow-v1m1`` exactly):

``hit_prediction="x"``
    The hit head predicts the clean hit ``x`` instead of the velocity, and the
    velocity follows as ``(x - x_t) / (1 - t)``. A clean hit lies on the
    sensors at every flow time, unlike a velocity, and the last sampling step
    returns the prediction itself.

``sensor_pointer=True`` (needs the sensors in the batch)
    The predicted hit is pulled onto the sensors of the batch. The head first
    predicts a free point ``p``: its output with ``hit_prediction="x"``, the
    clean hit that its velocity implies, ``x_t + (1 - t) * v``, with ``"v"``.
    Each of the ``pointer_candidates`` sensors
    nearest to ``p`` offers its own nearest point to ``p``, and the prediction
    is ``p + g * (sum_j w_j * point_j - p)``. The weights ``w`` are a softmax
    over the candidates of ``-sharpness * distance^2`` (plus, with
    ``pointer_keys``, a learned match between the hit token and an embedding
    of the sensor); ``sharpness`` and the gate ``g`` are predicted per hit.
    The model so picks a sensor from the list it is given, as from a code
    book, but the output stays a space point and no sensor is stored in the
    weights: another detector is another list.

``sensor_features=True``
    Every hit token is told where the sensors nearest to its current (noisy)
    position are: the offsets to the ``feature_sensors`` nearest sensors,
    nearest first, on a logarithmic scale. This is a local, compressed view
    of the geometry that costs no extra tokens.

``sensor_tokens=True``
    Every sensor of a sample also enters the transformer as a context token.

Sensors are rows of 15 numbers (``pimm/models/setflow/geometry.py``). Batch
keys, in addition to those of ``SetFlow-v1m1``::

    sensor         (S, 15)  sensors of all samples; at least one per sample
    sensor_offset  (B,)     cumulative sensor counts
    hit_sensor     (N, 1)   optional: row of each hit's sensor within its
                            sample (-1 if unknown), the target of the pointer loss
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from pimm.models.builder import MODELS
from pimm.models.utils import offset2batch

from .geometry import nearest_sensors, project_to_sensor, sensor_starts
from .layers import FourierEmbed
from .setflow_v1m1 import TARGET, SetFlow

__all__ = ["SetFlowGeometry"]


@MODELS.register_module("SetFlow-v1m2")
class SetFlowGeometry(SetFlow):
    """SetFlow with clean-hit prediction and detector sensors as input.

    Args:
        hit_prediction: ``"v"`` (velocity, as ``SetFlow-v1m1``) or ``"x"`` (clean hit).
        time_eps: With ``"x"`` or the pointer, the hit loss is
            ``|x - x_true|^2 / max(1 - t, time_eps)^2`` for the predicted clean
            hit ``x``: the velocity loss, with its weight capped near ``t = 1``.
        sensor_pointer: Pull predicted hits onto the sensors of the batch.
        pointer_candidates: Number of nearest sensors a hit chooses among.
        pointer_keys: Add a learned hit-sensor match to the candidate weights.
        pointer_dim: Width of the hit queries and sensor keys of that match.
        pointer_loss_weight: Weight of the cross-entropy between the candidate
            weights and the true sensor (``hit_sensor``), for the target hits
            whose true sensor is a candidate; ``0`` disables it.
        snap_unit: Distance, in the units of ``metric_scale``, at which a
            sensor's weight falls off at the initial sharpness.
        metric_scale: Physical size of one unit of each normalised hit
            coordinate (the ``scale`` of the hits' ``Standardize``), so that
            distances to sensors are isotropic.
        sensor_features: Add the offsets to the nearest sensors to every hit token.
        feature_sensors: Number of nearest sensors described to a hit.
        feature_unit: Offset, in the units of ``metric_scale``, below which the
            offset features are linear and above which they are logarithmic.
        sensor_tokens: Add one context token per sensor to the transformer.

    The remaining arguments are those of :class:`SetFlow`.
    """

    metric: torch.Tensor

    def __init__(
        self,
        hit_prediction="v",
        time_eps=0.05,
        sensor_pointer=False,
        pointer_candidates=16,
        pointer_keys=False,
        pointer_dim=128,
        pointer_loss_weight=0.0,
        snap_unit=10.0,
        metric_scale=(1.0, 1.0, 1.0),
        sensor_features=False,
        feature_sensors=4,
        feature_unit=1.0,
        sensor_tokens=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if hit_prediction not in ("v", "x"):
            raise ValueError(f"Unknown hit_prediction {hit_prediction!r}")
        self.hit_prediction = hit_prediction
        self.time_eps = float(time_eps)
        self.sensor_pointer = bool(sensor_pointer)
        self.pointer_candidates = int(pointer_candidates)
        self.pointer_keys = bool(pointer_keys) and self.sensor_pointer
        self.pointer_dim = int(pointer_dim)
        self.pointer_loss_weight = float(pointer_loss_weight)
        self.snap_unit = float(snap_unit)
        self.sensor_features = bool(sensor_features)
        self.feature_sensors = int(feature_sensors)
        self.feature_unit = float(feature_unit)
        self.sensor_tokens = bool(sensor_tokens)
        self.register_buffer(
            "metric", torch.tensor(metric_scale).float(), persistent=False
        )

        embed_dim = self.set_embed.shape[1]
        bands = {"num_bands": kwargs.get("num_bands", 20)}
        bands["min_freq"] = kwargs.get("min_freq", 0.125)
        bands["max_freq"] = kwargs.get("max_freq", 64.0)
        added: list[nn.Module] = []
        if self.sensor_pointer:
            # Log sharpness and gate logit of the pull, per hit.
            self.pointer_head = self._head(embed_dim, 2)
            added.append(self.pointer_head)
        if self.sensor_features:
            # asinh offsets span about +-8 from a micron to the size of the detector.
            self.feature_embed = FourierEmbed(
                3 * self.feature_sensors,
                embed_dim,
                num_bands=8,
                min_freq=0.05,
                max_freq=2.0,
            )
            added.append(self.feature_embed)
        if self.sensor_tokens:
            # Centre and half sides; the dual vectors repeat them.
            self.sensor_embed = FourierEmbed(9, embed_dim, **bands)
            self.sensor_set_embed = nn.Parameter(torch.zeros(embed_dim))
            nn.init.trunc_normal_(self.sensor_set_embed, std=0.02)
            added.append(self.sensor_embed)
        if self.pointer_keys:
            self.pointer_query = nn.Linear(embed_dim, self.pointer_dim)
            if self.sensor_tokens:
                self.pointer_key = nn.Linear(embed_dim, self.pointer_dim)
            else:
                self.pointer_key = FourierEmbed(9, self.pointer_dim, **bands)
            added += [self.pointer_query, self.pointer_key]
        for module in added:
            module.apply(self._init_weights)
        if self.sensor_pointer:
            # Sharpness and gate start at the same value for every hit.
            last = self.pointer_head[-1]
            assert isinstance(last, nn.Linear)
            nn.init.zeros_(last.weight)

    # ----------------------------------------------------------------- hooks

    def _context(self, input_dict):
        if "sensor" not in input_dict:
            if self.sensor_pointer or self.sensor_tokens or self.sensor_features:
                raise KeyError(
                    "This model needs `sensor` and `sensor_offset` in the batch"
                )
            return None
        sensor = input_dict["sensor"].float()
        offset = input_dict["sensor_offset"].long()
        context = {"sensor": sensor, "sensor_offset": offset}
        hit_sensor = input_dict.get("hit_sensor")
        if hit_sensor is not None:
            # Row within the sample -> row of `sensor`.
            local = hit_sensor.reshape(-1).long()
            starts, _ = sensor_starts(offset)
            hit_batch = offset2batch(input_dict["offset"].long())
            context["hit_sensor"] = torch.where(
                local >= 0, local + starts[hit_batch], -1
            )
        return context

    def _hit_tokens(self, hit, batch, context):
        tokens = super()._hit_tokens(hit, batch, context)
        if not self.sensor_features:
            return tokens
        sensor = context["sensor"]
        hit = hit.float()
        index, _ = nearest_sensors(
            hit,
            batch,
            sensor,
            context["sensor_offset"],
            self.metric,
            k=self.feature_sensors,
        )
        offset = project_to_sensor(hit[:, None], sensor[index]) - hit[:, None]
        offset = torch.asinh(offset * (self.metric / self.feature_unit))
        return tokens + self.feature_embed(offset.flatten(1))

    def _context_tokens(self, context):
        if not self.sensor_tokens:
            return None
        sensor = context["sensor"]
        ones = sensor.new_ones(len(sensor))
        tokens = (
            self.sensor_embed(sensor[:, :9])
            + self.time_embed(ones)
            + self.sensor_set_embed
        )
        return tokens, offset2batch(context["sensor_offset"])

    def _hit_velocity(self, tokens, hit, time, batch, context, context_tokens):
        out = self.hit_head(tokens)
        direct = self.hit_prediction == "x"
        if not direct and not self.sensor_pointer:
            return out
        # Only targets (t < 1) have a velocity; context hits stay where they are.
        target = time < 1
        remaining = (1 - time[target]).clamp(min=1e-6)[:, None]
        free = out[target] if direct else hit[target] + remaining * out[target]
        clean = free
        if self.sensor_pointer:
            clean = self._pull(
                tokens[target], free, batch[target], context, context_tokens
            )
            context["pointer_target"] = target
        velocity = torch.zeros_like(out)
        if direct:
            velocity[target] = (clean - hit[target]) / remaining
        else:
            velocity[target] = out[target] + (clean - free) / remaining
        return velocity

    def _pull(self, tokens, point, batch, context, context_tokens):
        """Pull the free predictions ``point`` onto the nearest sensors of their samples."""
        sensor = context["sensor"]
        index, _ = nearest_sensors(
            point.detach(),
            batch,
            sensor,
            context["sensor_offset"],
            self.metric,
            k=self.pointer_candidates,
        )
        offered = project_to_sensor(point[:, None], sensor[index])  # (n, K, 3)
        distance2 = (
            ((point[:, None] - offered) * (self.metric / self.snap_unit)).pow(2).sum(-1)
        )
        log_sharpness, gate = self.pointer_head(tokens).unbind(dim=1)
        sharpness = log_sharpness.clamp(-10, 12).exp()[:, None]
        match = 0.0
        if self.pointer_keys:
            source = context_tokens if self.sensor_tokens else sensor[:, :9]
            keys = self.pointer_key(source)[index]  # (n, K, pointer_dim)
            query = self.pointer_query(tokens)
            match = (query[:, None] * keys).sum(-1) / math.sqrt(self.pointer_dim)
        weight = (match - sharpness * distance2).softmax(dim=1)
        pulled = (weight[..., None] * offered).sum(dim=1)
        # The pointer loss teaches which candidate to choose, not where the free
        # point goes: that would pull it from the mean towards the likeliest sensor.
        context["pointer"] = (match - sharpness * distance2.detach(), index)
        return point + gate.sigmoid()[:, None] * (pulled - point)

    def _loss_weight(self, name, time):
        if name != "hit" or not (self.hit_prediction == "x" or self.sensor_pointer):
            return 1.0
        # (x - x_true)^2 / (1 - t)^2 becomes (x - x_true)^2 / max(1 - t, eps)^2.
        return ((1 - time) / (1 - time).clamp(min=self.time_eps)).pow(2)

    def _finish(self, output, context):
        if context is None or "pointer" not in context or "hit_sensor" not in context:
            return
        logits, index = context["pointer"]
        target = context["pointer_target"]
        if len(target) != len(context["hit_sensor"]):
            return  # some hits were left out of the transformer: rows do not line up
        match = index == context["hit_sensor"][target][:, None]
        offered = match.any(dim=1)
        hit = match.gather(1, logits.argmax(dim=1)[:, None])[:, 0]
        count = max(len(logits), 1)
        # Diagnostics: how often the true sensor is offered, and how often it is chosen.
        output["pointer_offered"] = offered.sum() / count
        output["pointer_acc"] = hit.sum() / count
        if self.pointer_loss_weight > 0 and offered.any():
            loss = F.cross_entropy(
                logits[offered], match[offered].float().argmax(dim=1)
            )
            output["pointer_loss"] = loss
            output["loss"] = output["loss"] + self.pointer_loss_weight * loss

    # -------------------------------------------------------------- sampling

    @torch.no_grad()
    def sample(
        self,
        input_dict,
        task,
        num_steps=32,
        sampler="heun",
        time_power=2.0,
        generator=None,
        snap=False,
    ):
        """As :meth:`SetFlow.sample`; ``snap`` moves each generated hit onto its nearest sensor."""
        out = super().sample(
            input_dict, task, num_steps, sampler, time_power, generator
        )
        if snap:
            hit = out["hit"].float()
            index, _ = nearest_sensors(
                hit,
                offset2batch(input_dict["offset"].long()),
                input_dict["sensor"].float(),
                input_dict["sensor_offset"],
                self.metric,
            )
            snapped = project_to_sensor(hit, input_dict["sensor"].float()[index[:, 0]])
            out["hit"] = torch.where((out["hit_role"] == TARGET)[:, None], snapped, hit)
        return out
