"""SetFlow-v1m1: multi-task flow matching between detector hits and truth particles.

One event (or crop of one) is two sets of continuous vectors: its hits and its
truth particles. Every training sample draws one task, which gives each set a
role:

    task     hits                         particles
    recon    context                      target      hits -> particles
    sim      target                       context     particles -> hits
    mask     split into context / target  absent *    some hits -> the other hits
    uncond   target                       absent      nothing -> hits

A context element enters the transformer clean, at flow time 1. A target
element enters as ``x_t = t * x + (1 - t) * noise`` and the model regresses its
velocity ``x - noise`` (rectified flow), so every task is conditional
generation of one set given another. Absent sets contribute no tokens.
(*) With ``mask_particle_prob`` a ``mask`` sample keeps its particles as
clean context with that probability, so some hits are generated from the
other hits and the particles. All
tokens of a sample attend to each other; a token is identified only by the
Fourier embedding of its own continuous vector, so there are no detector
element indices or other categorical inputs.

By default a set is unordered, and a noisy target cannot tell which element it
is to become. With ``hit_order`` the hits are ordered along a space-filling
curve through their true positions (the serialization of the Panda models) and
every hit token also carries its position along the curve as a number in
``(0, 1)``, so the ``k``-th target always becomes the ``k``-th hit.
With ``particle_order`` the particles are ordered in the same way, by
descending transverse momentum: the ``k``-th target particle always becomes
the ``k``-th hardest one.

The number of target elements is given by the number of target tokens: this
model does not predict multiplicities.

Batch contract (packed, see ``pimm.datasets.utils.collate_fn``)::

    feat             (N, hit_dim)       normalised hit vectors
    offset           (B,)               cumulative hit counts
    particle         (P, particle_dim)  normalised particle vectors
    particle_offset  (B,)               cumulative particle counts
    hit_noise        (N, hit_dim)       optional: noise paired with each hit
    particle_noise   (P, particle_dim)  optional: noise paired with each particle

Without the optional keys every target starts from independent noise. With
them (see ``PairedNoise``) a target starts from the noise vector paired with
it, except in the ``mask`` task, which always uses independent noise.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.init import trunc_normal_

from pimm.models.builder import MODELS
from pimm.models.utils import offset2batch
from pimm.models.utils.serialization import encode

from .layers import Block, FourierEmbed, PackedLayout, TimeEmbed

__all__ = ["SetFlow"]

TASKS = ("recon", "sim", "mask", "uncond")
RECON, SIM, MASK, UNCOND = range(4)
CONTEXT, TARGET, ABSENT = range(3)
# Role of the particle set under each task, indexed by task id.
_PARTICLE_ROLE = (TARGET, CONTEXT, ABSENT, ABSENT)


@MODELS.register_module("SetFlow-v1m1")
class SetFlow(nn.Module):
    """Multi-task flow-matching transformer over hit and particle sets.

    Args:
        hit_dim: Width of a hit vector (``feat``).
        particle_dim: Width of a particle vector (``particle``).
        embed_dim, depth, num_heads, mlp_ratio, qk_norm, drop_path: Transformer size.
        num_bands, min_freq, max_freq: Fourier features of the input vectors,
            in cycles per unit of the normalised inputs.
        task_probs: Probability of each task in ``TASKS`` for a training sample.
        mask_ratio: ``(low, high)`` range of the fraction of hits that are
            targets in the ``mask`` task, drawn per sample.
        halfspace_prob: Probability that a ``mask`` sample hides the hits on
            one side of a random plane (the given fraction of them) instead of
            a random subset.
        mask_particle_prob: Probability that a ``mask`` sample has its
            particles as context; otherwise they are absent. ``0`` (the
            default) draws no random numbers for it, so earlier runs
            reproduce exactly.
        hit_loss_weight, particle_loss_weight: Weights of the two flow losses.
        enable_flash: Use FlashAttention on CUDA; otherwise padded attention.
        hit_order: Space-filling curve that orders the hits: ``"z"``,
            ``"z-trans"``, ``"hilbert"`` or ``"hilbert-trans"``; ``None``
            leaves them unordered.
        order_range: The curve covers ``[-order_range, order_range]`` in each
            normalised hit coordinate; hits outside are clamped to the edge.
        order_depth: Bits per coordinate of the curve's grid.
        particle_order: ``"pt"`` orders the particles of a sample by descending
            transverse momentum, read as ascending ``|q / pT|`` from the first
            particle column (which must be centred on zero), and gives every
            particle token its position in that order; ``None`` leaves them
            unordered.
    """

    task_probs: torch.Tensor

    def __init__(
        self,
        hit_dim=3,
        particle_dim=6,
        embed_dim=384,
        depth=8,
        num_heads=6,
        mlp_ratio=4.0,
        qk_norm=True,
        drop_path=0.0,
        num_bands=20,
        min_freq=0.125,
        max_freq=64.0,
        task_probs=None,
        mask_ratio=(0.2, 0.9),
        halfspace_prob=0.5,
        mask_particle_prob=0.0,
        hit_loss_weight=1.0,
        particle_loss_weight=1.0,
        enable_flash=True,
        hit_order=None,
        order_range=4.0,
        order_depth=12,
        particle_order=None,
    ):
        super().__init__()
        if hit_order is not None and hit_dim != 3:
            raise ValueError("hit_order needs three-dimensional hits")
        self.hit_order = hit_order
        self.order_range = float(order_range)
        self.order_depth = int(order_depth)
        if particle_order not in (None, "pt"):
            raise ValueError(f"particle_order must be None or 'pt', got {particle_order!r}")
        self.particle_order = particle_order
        if task_probs is None:
            task_probs = {"recon": 0.3, "sim": 0.3, "mask": 0.3, "uncond": 0.1}
        unknown = set(task_probs) - set(TASKS)
        if unknown:
            raise ValueError(f"Unknown tasks {sorted(unknown)}; choose from {TASKS}")
        probs = torch.tensor([float(task_probs.get(name, 0.0)) for name in TASKS])
        self.register_buffer("task_probs", probs / probs.sum(), persistent=False)
        self.mask_ratio = tuple(mask_ratio)
        self.halfspace_prob = float(halfspace_prob)
        if not 0.0 <= mask_particle_prob <= 1.0:
            raise ValueError(
                f"mask_particle_prob must be in [0, 1], got {mask_particle_prob}"
            )
        self.mask_particle_prob = float(mask_particle_prob)
        self.hit_loss_weight = float(hit_loss_weight)
        self.particle_loss_weight = float(particle_loss_weight)

        self.hit_embed = FourierEmbed(hit_dim, embed_dim, num_bands, min_freq, max_freq)
        self.particle_embed = FourierEmbed(particle_dim, embed_dim, num_bands, min_freq, max_freq)
        self.time_embed = TimeEmbed(embed_dim)
        # Ranks of a set of up to a few thousand hits differ by 1e-3 or less.
        self.rank_embed = (
            FourierEmbed(1, embed_dim, num_bands=num_bands, min_freq=0.5, max_freq=2048.0)
            if hit_order is not None
            else None
        )
        # A wedge holds up to a few tens of particles: ranks differ by 1e-2 or more.
        self.particle_rank_embed = (
            FourierEmbed(1, embed_dim, num_bands=num_bands, min_freq=0.5, max_freq=128.0)
            if particle_order is not None
            else None
        )
        self.set_embed = nn.Parameter(torch.zeros(2, embed_dim))
        self.blocks = nn.ModuleList(
            Block(embed_dim, num_heads, mlp_ratio, qk_norm, drop_path, enable_flash)
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.hit_head = self._head(embed_dim, hit_dim)
        self.particle_head = self._head(embed_dim, particle_dim)

        self.apply(self._init_weights)
        trunc_normal_(self.set_embed, std=0.02)
        for head in (self.hit_head, self.particle_head):
            last = head[-1]
            assert isinstance(last, nn.Linear)
            nn.init.zeros_(last.weight)

    @staticmethod
    def _head(embed_dim, out_dim):
        return nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, out_dim))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------ roles

    def _unpack(self, input_dict):
        hit, particle = input_dict["feat"].float(), input_dict["particle"].float()
        hit_batch = offset2batch(input_dict["offset"].long())
        particle_batch = offset2batch(input_dict["particle_offset"].long())
        return hit, particle, hit_batch, particle_batch, len(input_dict["offset"])

    def _mask_targets(self, hit, hit_batch, batch_size, generator):
        """Target flag per hit for the ``mask`` task (computed for every sample)."""
        device = hit.device

        def rand(*shape):
            return torch.rand(*shape, device=device, generator=generator)

        low, high = self.mask_ratio
        ratio = low + (high - low) * rand(batch_size)
        halfspace = rand(batch_size) < self.halfspace_prob

        # Fractional rank of each hit along a random direction of its sample.
        direction = torch.randn(batch_size, hit.shape[1], device=device, generator=generator)
        projection = (hit * direction[hit_batch]).sum(dim=1)
        order = torch.argsort(projection)
        order = order[torch.argsort(hit_batch[order], stable=True)]
        counts = torch.bincount(hit_batch, minlength=batch_size)
        starts = counts.cumsum(0) - counts
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order), device=device) - starts[hit_batch[order]]
        rank_fraction = (rank + 0.5) / counts[hit_batch]

        score = torch.where(halfspace[hit_batch], rank_fraction, rand(len(hit)))
        return score < ratio[hit_batch]

    def _roles(self, task, hit, hit_batch, particle_batch, batch_size, generator):
        """Role of every hit and particle under the per-sample task ids."""
        hit_task = task[hit_batch]
        hit_role = torch.full_like(hit_batch, TARGET)
        hit_role[hit_task == RECON] = CONTEXT
        masked = hit_task == MASK
        if masked.any():
            targets = self._mask_targets(hit, hit_batch, batch_size, generator)
            hit_role[masked & ~targets] = CONTEXT
        particle_role = torch.tensor(_PARTICLE_ROLE, device=task.device)[task[particle_batch]]
        if self.mask_particle_prob > 0 and masked.any():
            present = torch.rand(batch_size, device=task.device, generator=generator)
            present = present < self.mask_particle_prob
            shown = (task[particle_batch] == MASK) & present[particle_batch]
            particle_role[shown] = CONTEXT
        return hit_role, particle_role

    def _hit_rank(self, hit, hit_batch, hit_role, batch_size):
        """Position of each hit along the space-filling curve, in ``(0, 1)``.

        Hits are ranked among the hits of their sample that share their role,
        so a target's rank says nothing about the context and the ranks of
        ``n`` targets are always ``(k + 0.5) / n``: to generate, hand them out
        in any order. Returns ``None`` when the model is unordered.
        """
        if self.hit_order is None:
            return None
        cells = 2**self.order_depth
        grid = ((hit / self.order_range + 1) * (0.5 * cells)).long().clamp(0, cells - 1)
        code = encode(grid, depth=self.order_depth, order=self.hit_order)
        group = hit_batch * 3 + hit_role
        order = torch.argsort(code, stable=True)
        order = order[torch.argsort(group[order], stable=True)]
        counts = torch.bincount(group, minlength=3 * batch_size)
        starts = counts.cumsum(0) - counts
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order), device=hit.device) - starts[group[order]]
        return (rank + 0.5) / counts[group]

    def _particle_rank(self, particle, particle_batch, batch_size):
        """Position of each particle in the pT order of its sample, in ``(0, 1)``.

        The hardest of ``n`` particles has rank ``0.5 / n``, the softest
        ``(n - 0.5) / n``. As for the hits, the ranks of ``n`` targets are
        always ``(k + 0.5) / n``: to generate, hand them out in any order.
        Returns ``None`` when the model is unordered.
        """
        if self.particle_order is None:
            return None
        order = torch.argsort(particle[:, 0].abs(), stable=True)  # |q / pT|
        order = order[torch.argsort(particle_batch[order], stable=True)]
        counts = torch.bincount(particle_batch, minlength=batch_size)
        starts = counts.cumsum(0) - counts
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order), device=particle.device) - starts[particle_batch[order]]
        return (rank + 0.5) / counts[particle_batch]

    def _tasks(self, task, batch_size, device, generator):
        if task is not None:
            return torch.full((batch_size,), TASKS.index(task), device=device)
        return torch.multinomial(self.task_probs, batch_size, replacement=True, generator=generator)

    # --------------------------------------------------------------- network

    # Hooks for models that extend this one (see ``setflow_v1m2.py``).

    def _context(self, input_dict) -> dict | None:
        """Extra inputs of a batch, handed to the other hooks; ``None`` here."""
        return None

    def _hit_tokens(self, hit, batch, context):
        """Embedding of the kept hits (before rank, time and set embeddings)."""
        return self.hit_embed(hit)

    def _hit_velocity(self, tokens, hit, time, batch, context):
        """Velocity of the kept hits from their output tokens."""
        return self.hit_head(tokens)

    def _loss_weight(self, name, time):
        """Weight of the squared velocity error of set ``name`` at flow time ``time``."""
        return 1.0

    def _particle_outputs(self, tokens, keep, role, context):
        """Further outputs from the output tokens of the kept particles, into ``context``.

        ``keep`` flags the particles that have a token, ``role`` is the role of all.
        """

    def _finish(self, output, context):
        """Add terms to the losses in ``output`` (in place)."""

    def _sampled(self, out, context):
        """Add entries to the result of :meth:`sample` (in place)."""

    def _velocity(
        self, hit, hit_time, hit_role, hit_batch, particle, particle_time, particle_role,
        particle_batch, batch_size, hit_rank=None, context=None, particle_rank=None,
    ):
        """Predicted velocity of every hit and particle; zero for absent ones."""
        hit_keep, particle_keep = hit_role != ABSENT, particle_role != ABSENT
        hit_tokens = self._hit_tokens(hit[hit_keep], hit_batch[hit_keep], context)
        if self.rank_embed is not None:
            assert hit_rank is not None, "an ordered model needs hit_rank"
            hit_tokens = hit_tokens + self.rank_embed(hit_rank[hit_keep][:, None])
        particle_tokens = self.particle_embed(particle[particle_keep])
        if self.particle_rank_embed is not None:
            assert particle_rank is not None, "an ordered model needs particle_rank"
            particle_tokens = particle_tokens + self.particle_rank_embed(
                particle_rank[particle_keep][:, None]
            )
        tokens = torch.cat(
            [
                hit_tokens + self.time_embed(hit_time[hit_keep]) + self.set_embed[0],
                particle_tokens
                + self.time_embed(particle_time[particle_keep])
                + self.set_embed[1],
            ]
        )
        batch = torch.cat([hit_batch[hit_keep], particle_batch[particle_keep]])
        # Store each sample's tokens back to back; empty samples take no space.
        order = torch.argsort(batch, stable=True)
        lengths = torch.bincount(batch, minlength=batch_size)
        x = tokens[order]
        if len(x) > 0:
            layout = PackedLayout(lengths[lengths > 0])
            for block in self.blocks:
                x = block(x, layout)
        x = self.norm(x)
        tokens = torch.empty_like(x)
        tokens[order] = x

        num_hits = int(hit_keep.sum())
        # The heads set the precision of the generated vectors: keep them in float32.
        with torch.autocast(device_type=x.device.type, enabled=False):
            hit_out = self._hit_velocity(
                tokens[:num_hits].float(), hit[hit_keep].float(), hit_time[hit_keep],
                hit_batch[hit_keep], context,
            )
            particle_out = self.particle_head(tokens[num_hits:].float())
            self._particle_outputs(
                tokens[num_hits:].float(), particle_keep, particle_role, context
            )
        hit_velocity = hit_out.new_zeros(hit.shape)
        hit_velocity[hit_keep] = hit_out
        particle_velocity = particle_out.new_zeros(particle.shape)
        particle_velocity[particle_keep] = particle_out
        return hit_velocity, particle_velocity

    # -------------------------------------------------------------- features

    @torch.no_grad()
    def encode(self, input_dict, layer=None):
        """Per-hit features with every hit as clean context and no particles.

        This is the representation that probes read (see
        ``PanopticProbeEvaluator``): the network sees only the hits, at flow
        time 1, so nothing about the truth particles enters.

        Args:
            input_dict: Packed batch with ``feat`` and ``offset``.
            layer: Return the output of this block (``0`` is the first);
                ``None`` returns the final, layer-normalised tokens.

        Returns:
            ``(N, embed_dim)`` features, in the row order of ``feat``.
        """
        if layer is not None and not 0 <= layer < len(self.blocks):
            raise ValueError(f"layer must be in [0, {len(self.blocks)}) or None, got {layer}")
        hit = input_dict["feat"].float()
        offset = input_dict["offset"].long()
        hit_batch, batch_size = offset2batch(offset), len(offset)
        x = self.hit_embed(hit) + self.time_embed(hit.new_ones(len(hit))) + self.set_embed[0]
        if self.rank_embed is not None:
            hit_role = torch.full_like(hit_batch, CONTEXT)
            hit_rank = self._hit_rank(hit, hit_batch, hit_role, batch_size)
            assert hit_rank is not None
            x = x + self.rank_embed(hit_rank[:, None])
        if len(x) > 0:
            # Packed rows are already grouped by sample.
            lengths = torch.bincount(hit_batch, minlength=batch_size)
            layout = PackedLayout(lengths[lengths > 0])
            for index, block in enumerate(self.blocks):
                x = block(x, layout)
                if index == layer:
                    return x
        return self.norm(x)

    # -------------------------------------------------------------- training

    def forward(self, input_dict, task=None, generator=None):
        """Flow-matching losses for one batch.

        Args:
            input_dict: Packed batch, see the module docstring.
            task: Force one task from ``TASKS`` on every sample; ``None`` draws
                a task per sample from ``task_probs``.
            generator: ``torch.Generator`` on the batch device for a
                reproducible draw of tasks, masks, times and noise.
        """
        hit, particle, hit_batch, particle_batch, batch_size = self._unpack(input_dict)
        device = hit.device
        tasks = self._tasks(task, batch_size, device, generator)
        hit_role, particle_role = self._roles(
            tasks, hit, hit_batch, particle_batch, batch_size, generator
        )

        time = torch.rand(batch_size, device=device, generator=generator)
        losses, errors = {}, {}
        inputs = []
        for name, x, batch, role in (
            ("hit", hit, hit_batch, hit_role),
            ("particle", particle, particle_batch, particle_role),
        ):
            noise = torch.randn(x.shape, device=device, generator=generator)
            paired = input_dict.get(f"{name}_noise")
            if paired is not None:
                # Paired noise is matched to a whole set; ``mask`` splits the
                # set, where a part of the matching is no longer plain noise.
                whole = (tasks[batch] != MASK)[:, None]
                noise = torch.where(whole, paired.float(), noise)
            target = role == TARGET
            t = torch.where(target, time[batch], 1.0)
            inputs += [t[:, None] * x + (1 - t[:, None]) * noise, t, role, batch]
            errors[name] = (x - noise, target, t)

        hit_rank = self._hit_rank(hit, hit_batch, hit_role, batch_size)
        particle_rank = self._particle_rank(particle, particle_batch, batch_size)
        context = self._context(input_dict)
        hit_velocity, particle_velocity = self._velocity(
            *inputs, batch_size=batch_size, hit_rank=hit_rank, context=context,
            particle_rank=particle_rank,
        )
        velocity = {"hit": hit_velocity, "particle": particle_velocity}
        output = {}
        for name, batch in (("hit", hit_batch), ("particle", particle_batch)):
            truth, target, t = errors[name]
            squared = (velocity[name] - truth).pow(2)
            error = squared.mean(dim=1) * target
            error = error * self._loss_weight(name, t)
            losses[name] = error.sum() / target.sum().clamp(min=1)
            if name == "particle" and not self.training:
                # The particle loss column by column, for evaluators (the
                # training loop logs every output as a scalar).
                weight = (target * self._loss_weight(name, t))[:, None]
                output["particle_column_loss"] = (squared * weight).sum(dim=0) / target.sum().clamp(min=1)
            # Per-task loss, only for tasks with targets in this batch.
            for index, task_name in enumerate(TASKS):
                chosen = target & (tasks[batch] == index)
                if chosen.any():
                    output[f"loss_{task_name}"] = error[chosen].mean()
        output["hit_loss"] = losses["hit"]
        output["particle_loss"] = losses["particle"]
        output["loss"] = (
            self.hit_loss_weight * losses["hit"] + self.particle_loss_weight * losses["particle"]
        )
        self._finish(output, context)
        return output

    # -------------------------------------------------------------- sampling

    @torch.no_grad()
    def sample(
        self, input_dict, task, num_steps=32, sampler="heun", time_power=2.0, generator=None
    ):
        """Generate the target set of ``task`` for every sample of a batch.

        Integrates the learned velocity from noise at ``t = 0`` to ``t = 1`` on
        the grid ``t_k = 1 - (1 - k / num_steps) ** time_power``, with Euler or
        Heun steps. The batch provides the context and the number of targets.

        Returns:
            dict with ``hit`` and ``particle`` (context rows unchanged, target
            rows generated, in normalised units) and ``hit_role`` /
            ``particle_role`` (``CONTEXT``, ``TARGET`` or ``ABSENT`` per row).
        """
        if sampler not in ("euler", "heun"):
            raise ValueError(f"Unknown sampler {sampler!r}")
        hit, particle, hit_batch, particle_batch, batch_size = self._unpack(input_dict)
        device = hit.device
        tasks = self._tasks(task, batch_size, device, generator)
        hit_role, particle_role = self._roles(
            tasks, hit, hit_batch, particle_batch, batch_size, generator
        )
        targets = [(hit_role == TARGET)[:, None], (particle_role == TARGET)[:, None]]
        state = [
            torch.where(target, torch.randn(x.shape, device=device, generator=generator), x)
            for x, target in zip((hit, particle), targets)
        ]

        # Ranks from the true sets only fix which output row takes which rank.
        hit_rank = self._hit_rank(hit, hit_batch, hit_role, batch_size)
        particle_rank = self._particle_rank(particle, particle_batch, batch_size)
        context = self._context(input_dict)

        def velocity(state, t):
            times = [torch.where(target[:, 0], t, 1.0) for target in targets]
            out = self._velocity(
                state[0], times[0], hit_role, hit_batch,
                state[1], times[1], particle_role, particle_batch, batch_size,
                hit_rank=hit_rank, context=context, particle_rank=particle_rank,
            )
            return [v * target for v, target in zip(out, targets)]

        grid = 1 - (1 - torch.linspace(0, 1, num_steps + 1, device=device)) ** time_power
        for step in range(num_steps):
            t0, t1 = grid[step], grid[step + 1]
            slope = velocity(state, t0)
            if sampler == "heun" and step < num_steps - 1:
                ahead = [x + (t1 - t0) * v for x, v in zip(state, slope)]
                slope = [(v + w) / 2 for v, w in zip(slope, velocity(ahead, t1))]
            state = [x + (t1 - t0) * v for x, v in zip(state, slope)]
        out = {
            "hit": state[0],
            "particle": state[1],
            "hit_role": hit_role,
            "particle_role": particle_role,
        }
        self._sampled(out, context)
        return out
