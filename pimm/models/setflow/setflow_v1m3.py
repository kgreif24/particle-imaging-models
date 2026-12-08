"""SetFlow-v1m3: SetFlow-v1m2 with a species classifier on the particle tokens.

The particle vectors that SetFlow generates are continuous track parameters.
The species of a particle (electron, muon, pion, ...) is a class, and this
model predicts it with a second head on the output token of every particle
that the model is generating (the ``recon`` task: particles from hits),
trained with a cross-entropy at every flow time. Early in the flow a particle
token knows little about the particle it will become and the head falls back
on the species mix; at the end it sees the finished track among the hits.
:meth:`sample` returns the logits of its last step, so the species is read
out as a probability and not drawn like the track parameters.
:meth:`classify` gives the logits for the true particles instead of generated
ones, which separates identifying a track from finding it.

The species is an output only: it is not part of the particle vector, so the
flow losses are those of ``SetFlow-v1m2`` and the ``sim`` task (hits from
particles) is not told the species.

Batch keys, in addition to those of ``SetFlow-v1m2``::

    particle_species  (P,)  optional: class of each particle in
                            ``[0, num_species)``, ``-1`` to leave it out of the loss
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from pimm.models.builder import MODELS

from .setflow_v1m1 import TARGET
from .setflow_v1m2 import SetFlowGeometry

__all__ = ["SetFlowSpecies"]


@MODELS.register_module("SetFlow-v1m3")
class SetFlowSpecies(SetFlowGeometry):
    """SetFlow with detector sensors as input and a particle-species head.

    Args:
        num_species: Number of species classes.
        species_loss_weight: Weight of the species cross-entropy, averaged
            over the target particles of the batch, in the loss.

    The remaining arguments are those of :class:`SetFlowGeometry`.
    """

    def __init__(self, num_species=6, species_loss_weight=1.0, **kwargs):
        super().__init__(**kwargs)
        self.num_species = int(num_species)
        self.species_loss_weight = float(species_loss_weight)
        self.species_head = self._head(self.set_embed.shape[1], self.num_species)
        self.species_head.apply(self._init_weights)

    def _context(self, input_dict):
        context = super()._context(input_dict) or {}
        if "particle_species" in input_dict:
            context["species"] = input_dict["particle_species"].reshape(-1).long()
        return context

    def _particle_outputs(self, tokens, keep, role, context):
        logits = tokens.new_zeros(len(keep), self.num_species)
        logits[keep] = self.species_head(tokens)
        context["species_logits"] = logits
        context["species_target"] = role == TARGET

    def _finish(self, output, context):
        super()._finish(output, context)
        if "species" not in context:
            return
        logits, label = context["species_logits"], context["species"]
        chosen = context["species_target"] & (label >= 0)
        count = chosen.sum().clamp(min=1)
        # Summed over all rows, so the head is in the graph of every batch.
        error = F.cross_entropy(logits, label.clamp(min=0), reduction="none")
        loss = (error * chosen).sum() / count
        output["species_loss"] = loss
        output["species_acc"] = ((logits.argmax(dim=1) == label) & chosen).sum() / count
        output["loss"] = output["loss"] + self.species_loss_weight * loss

    def _sampled(self, out, context):
        # Logits of the last step of the flow, when the particles are all but final.
        out["particle_species"] = context["species_logits"]

    @torch.no_grad()
    def classify(self, input_dict, time=0.95, generator=None):
        """Species logits of the true particles of a batch, given its hits.

        Every particle enters as a target of the ``recon`` task late in the
        flow, at ``time``, where it is all but its true vector: the head then
        answers "which species left this track" without the model having to
        find the track first. The particle vector does not hold the species,
        so the label itself does not enter, but the true track parameters do:
        the species correlates with them (electrons and muons are often
        produced away from the beam line), so part of what this reads is that
        prior and not the pattern of the hits.

        Returns:
            ``(P, num_species)`` logits, in the row order of ``particle``.
        """
        hit, particle, hit_batch, particle_batch, batch_size = self._unpack(input_dict)
        tasks = self._tasks("recon", batch_size, hit.device, generator)
        hit_role, particle_role = self._roles(
            tasks, hit, hit_batch, particle_batch, batch_size, generator
        )
        noise = torch.randn(particle.shape, device=hit.device, generator=generator)
        context = self._context(input_dict)
        self._velocity(
            hit,
            hit.new_ones(len(hit)),
            hit_role,
            hit_batch,
            time * particle + (1 - time) * noise,
            particle.new_full((len(particle),), time),
            particle_role,
            particle_batch,
            batch_size,
            hit_rank=self._hit_rank(hit, hit_batch, hit_role, batch_size),
            context=context,
            particle_rank=self._particle_rank(particle, particle_batch, batch_size),
        )
        return context["species_logits"]
