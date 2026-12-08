"""SetFlow-v1m3: the species head on the particle tokens, and its metrics."""

from typing import Any

import pytest

torch = pytest.importorskip("torch")

import torch.nn.functional as F  # noqa: E402

from pimm.engines.hooks.eval.probes.setflow import SetFlowEvaluator  # noqa: E402
from pimm.models import build_model  # noqa: E402
from pimm.models.setflow.setflow_v1m1 import TASKS  # noqa: E402
from pimm.models.setflow.setflow_v1m3 import SetFlowSpecies  # noqa: E402

SIZES = ((7, 2), (12, 0), (5, 3))  # hits and particles of each sample
NUM_SPECIES = 4


def _toy_batch(seed=0) -> dict[str, Any]:
    generator = torch.Generator().manual_seed(seed)
    num_particles = sum(p for _, p in SIZES)
    return {
        "feat": torch.cat([torch.randn(n, 3, generator=generator) for n, _ in SIZES]),
        "offset": torch.tensor([n for n, _ in SIZES]).cumsum(0),
        "particle": torch.randn(num_particles, 6, generator=generator),
        "particle_offset": torch.tensor([p for _, p in SIZES]).cumsum(0),
        "particle_species": torch.tensor([0, 1, 2, 3, 1]),
    }


def _toy_model(model_type="SetFlow-v1m3", **kwargs: Any) -> Any:
    torch.manual_seed(0)
    cfg = {
        "type": model_type,
        "embed_dim": 32,
        "depth": 2,
        "num_heads": 2,
        "num_bands": 4,
    }
    if model_type == "SetFlow-v1m3":
        cfg["num_species"] = NUM_SPECIES
    model: Any = build_model(cfg | kwargs)
    # The heads start at zero; give them weights so outputs depend on the inputs.
    for head in (model.hit_head, model.particle_head):
        torch.nn.init.normal_(head[-1].weight, std=0.1)
    return model


def test_flow_losses_are_those_of_setflow_v1m2():
    batch = _toy_batch()
    models = [_toy_model("SetFlow-v1m2"), _toy_model("SetFlow-v1m3")]
    # Same weights; the species head is all that the first model lacks.
    missing = models[1].load_state_dict(models[0].state_dict(), strict=False)
    assert all(key.startswith("species_head.") for key in missing.missing_keys)
    plain, species = (
        model(batch, task="recon", generator=torch.Generator().manual_seed(1))
        for model in models
    )
    for key in ("hit_loss", "particle_loss"):
        torch.testing.assert_close(species[key], plain[key])
    torch.testing.assert_close(species["loss"], plain["loss"] + species["species_loss"])


@pytest.mark.parametrize("task", [None, *TASKS])
def test_every_task_trains_every_parameter(task):
    model = _toy_model()
    assert isinstance(model, SetFlowSpecies)
    output = model(_toy_batch(), task=task)
    assert all(torch.isfinite(value).all() for value in output.values())
    output["loss"].backward()
    # No parameter may drop out of the graph, whichever tasks a batch holds.
    assert all(p.grad is not None for p in model.parameters())
    if task in ("sim", "mask", "uncond"):  # no particle is being generated
        assert output["species_loss"] == 0 and output["species_acc"] == 0
        for name, parameter in model.named_parameters():
            if name.startswith("species_head."):
                assert parameter.grad is not None and parameter.grad.abs().sum() == 0


def test_species_loss_is_the_cross_entropy_of_the_labelled_targets():
    model = _toy_model(species_loss_weight=0.5)
    batch = _toy_batch()
    batch["particle_species"][1] = -1  # left out of the loss

    logits = {}
    hook = model.species_head.register_forward_hook(
        lambda module, args, out: logits.update(value=out.detach())
    )
    output = model(batch, task="recon")
    hook.remove()
    kept = batch["particle_species"] >= 0
    expected = F.cross_entropy(logits["value"][kept], batch["particle_species"][kept])
    torch.testing.assert_close(output["species_loss"], expected)
    right = logits["value"][kept].argmax(dim=1) == batch["particle_species"][kept]
    torch.testing.assert_close(output["species_acc"], right.float().mean())

    # A batch without labels trains the flow alone.
    del batch["particle_species"]
    assert "species_loss" not in model(batch, task="recon")


def test_sample_returns_the_species_logits_of_every_particle():
    model = _toy_model().eval()
    torch.nn.init.normal_(model.species_head[-1].weight, std=0.1)
    batch = _toy_batch()
    out = model.sample(
        batch, "recon", num_steps=2, generator=torch.Generator().manual_seed(0)
    )
    assert out["particle_species"].shape == (len(batch["particle"]), NUM_SPECIES)
    assert out["particle_species"].abs().sum(dim=1).min() > 0


def test_classify_reads_the_species_of_the_true_particles():
    model = _toy_model().eval()
    batch = _toy_batch()
    # The sign of a particle's first column as its "species": the head can
    # read it off the nearly clean particle vector that classify() feeds in.
    batch["particle_species"] = (batch["particle"][:, 0] > 0).long()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(150):
        generator = torch.Generator().manual_seed(step)
        loss = model(batch, task="recon", generator=generator)["loss"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    logits = model.classify(batch, generator=torch.Generator().manual_seed(0))
    assert logits.shape == (len(batch["particle"]), NUM_SPECIES)
    assert torch.equal(logits.argmax(dim=1), batch["particle_species"])
    again = model.classify(batch, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(logits, again)


def test_classify_and_sample_run_with_ordered_particles():
    model = _toy_model(particle_order="pt").eval()
    batch = _toy_batch()
    shape = (len(batch["particle"]), NUM_SPECIES)
    logits = model.classify(batch, generator=torch.Generator().manual_seed(0))
    assert logits.shape == shape and torch.isfinite(logits).all()
    out = model.sample(
        batch, "recon", num_steps=2, generator=torch.Generator().manual_seed(0)
    )
    assert out["particle_species"].shape == shape


def test_evaluator_scores_species_probabilities():
    hook = SetFlowEvaluator(pid_names=("e", "pi", "K"))
    label = torch.tensor([0, 1, 1, 2])

    perfect = 5.0 * F.one_hot(label, 3)
    metrics = hook._species_metrics(
        "recon_pid", [(perfect[:2], label[:2]), (perfect[2:], label[2:])]
    )
    assert metrics["recon_pid_acc"] == metrics["recon_pid_macro_recall"] == 1
    assert all(metrics[f"recon_pid_auc_{name}"] == 1 for name in ("e", "pi", "K"))
    assert metrics["ref_pid_acc"] == pytest.approx(0.5)  # always answering "pi"

    # The species mix as the answer for every particle: no separation.
    prior = torch.tensor([0.25, 0.5, 0.25]).log().expand(4, 3)
    metrics = hook._species_metrics("recon_pid", [(prior, label)])
    assert metrics["recon_pid_acc"] == pytest.approx(metrics["ref_pid_acc"])
    assert metrics["recon_pid_macro_recall"] == pytest.approx(1 / 3)
    assert all(
        metrics[f"recon_pid_auc_{name}"] == pytest.approx(0.5)
        for name in ("e", "pi", "K")
    )
