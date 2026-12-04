"""SetFlow on azimuthal wedges of ColliderML tracker events (ttbar, no pileup).

A sample is the hits in a random 1/16 wedge of one event plus the truth
particles seen in that wedge. Each sample trains one of four flow-matching
tasks: particles from hits, hits from particles, hits from other hits, or hits
from nothing. See ``pimm/models/setflow/setflow_v1m1.py``.

Set ``COLLIDERML_DATA_DIR`` (or ``data_root`` below) to the directory that
holds ``CERN__ColliderML-Release-1``.
"""

_base_ = ["../../_base_/default_runtime.py"]

batch_size = 256  # total across GPUs
batch_size_val = 64
num_worker = 16
clip_grad = 1.0
enable_amp = True
amp_dtype = "bfloat16"
evaluate = True
matmul_precision = "high"
seed = 0
use_wandb = False
wandb_project = "SetFlow-ColliderML"

# A median wedge of this width holds ~250 hits and ~7 target particles in
# ttbar pu0 (p95: ~490 and ~22). Narrow it for pileup samples.
num_wedges = 16
wedge_width = 2 * 3.141592653589793 / num_wedges

# Normalisation, measured on ttbar pu0 wedges of this width in the wedge frame.
# Hits: x (along the wedge axis), y, z in mm.
hit_center = (460.0, 0.0, 0.0)
hit_scale = (330.0, 65.0, 1350.0)
# Particles: q/pT [1/GeV], eta, phi [rad], asinh of the production vertex.
particle_center = (0.0, 0.0, 0.0, 1.4, 0.0, 0.0)
particle_scale = (1.1, 1.65, 0.3, 2.4, 1.8, 1.45)

model = {
    "type": "SetFlow-v1m1",
    "hit_dim": 3,
    "particle_dim": 6,
    "embed_dim": 384,
    "depth": 8,
    "num_heads": 6,
    "mlp_ratio": 4.0,
    "num_bands": 20,
    "min_freq": 0.125,
    "max_freq": 64.0,
    "task_probs": {"recon": 0.3, "sim": 0.3, "mask": 0.3, "uncond": 0.1},
    "mask_ratio": (0.2, 0.9),
    "halfspace_prob": 0.5,
}

epoch = 20
eval_every = 1000  # steps between validations and checkpoints
optimizer = {"type": "AdamW", "lr": 5.0e-4, "weight_decay": 0.05}
scheduler = {
    "type": "OneCycleLR",
    "max_lr": 5.0e-4,
    "pct_start": 0.05,
    "anneal_strategy": "cos",
    "div_factor": 10.0,
    "final_div_factor": 100.0,
}

transform = [
    # Particles are targets if they hit >= 3 layers inside the wedge with pT >= 0.5 GeV.
    {"type": "PhiWedgeCrop", "width": wedge_width, "min_layers": 3, "min_pt": 0.5},
    {"type": "ParticleTrackParams", "vertex_scale": (1.0, 1.0, 50.0)},
    {"type": "Standardize", "key": "coord", "center": hit_center, "scale": hit_scale},
    {
        "type": "Standardize",
        "key": "particle",
        "center": particle_center,
        "scale": particle_scale,
    },
    {"type": "ToTensor"},
    {
        "type": "Collect",
        "keys": ("coord", "particle", "instance_particle"),
        "offset_keys_dict": {"offset": "coord", "particle_offset": "particle"},
        "feat_keys": ("coord",),
    },
]

data = {
    "train": {
        "type": "ColliderMLTrackerIterableDataset",
        "data_root": None,
        "configs": ("ttbar_pu0",),
        "shards": (0, 190),
        "transform": transform,
        "samples_per_event": 4,
        "min_points": 8,
        "shuffle_buffer_size": 2048,
    },
    "val": {
        "type": "ColliderMLTrackerDataset",
        "data_root": None,
        "configs": ("ttbar_pu0",),
        "shards": (190, 191),
        "max_events": 1024,
        "transform": transform,
        "min_points": 8,
    },
}

hooks = [
    {"type": "CheckpointLoader"},
    {"type": "IterationTimer", "warmup_iter": 2},
    {"type": "InformationWriter", "log_frequency": 50},
    {
        "type": "SetFlowEvaluator",
        "every_n_steps": eval_every,
        "sample_batches": 8,
        "num_steps": 32,
        "hit_scale": hit_scale,
        "particle_scale": particle_scale,
    },
    # Linear probe of the hit representation: tracks (the targets above) are
    # things, the other hits are stuff. Fits on 512 validation wedges, scores 512.
    {"type": "PanopticProbeEvaluator", "every_n_steps": eval_every},
    {
        "type": "CheckpointSaver",
        "save_freq": eval_every,
        "evaluator_every_n_steps": eval_every,
    },
]

train = {"type": "DefaultTrainer"}
