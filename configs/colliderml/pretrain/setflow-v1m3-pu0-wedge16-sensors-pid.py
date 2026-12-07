"""SetFlow with sensors on wedges of every pileup-0 ColliderML sample, with a species head.

The hit and particle sets, the transformer and the sensor inputs are those of
``setflow-v1m2-ttbar-pu0-wedge16-sensors.py``. Three things change:

- Data: the seven pileup-0 samples instead of ``ttbar`` alone, in equal
  parts. A ``pileup_only`` shard holds about seven times the events of the
  others, so every read of a shard uses 1000 of its events. Validation takes
  the first 300 events of shard 190 of every sample, interleaved, so that the
  evaluators' leading samples mix all seven.
- Particle identification: ``SetFlow-v1m3`` classifies the species (e, mu,
  pi, K, p, other) of every particle it reconstructs from the hits, with a
  cross-entropy next to the flow losses.
- Scale and tracking: 100k steps at batch 1024 on four GPUs (an epoch is 1000
  steps), logged to Weights & Biases. Validation every 5000 steps adds the
  errors of all six track parameters, the species metrics and the feature
  distances of the generated hit sets (see ``SetFlowEvaluator``). All of
  them are written to ``train.log``; the 19 named in ``val_log_keys`` and
  ``probe_log_keys`` also go to Weights & Biases.

The normalisation is the one measured on ``ttbar``; in the other samples the
standardised columns have means within 0.3 and widths within 0.8 to 1.3.

    pimm launch --train.config colliderml/pretrain/setflow-v1m3-pu0-wedge16-sensors-pid \\
        --resources.nproc-per-node 4 --paths.exp-root <scratch dir>
"""

_base_ = ["./setflow-v1m2-ttbar-pu0-wedge16-sensors.py"]

batch_size = 1024  # total: 256 per GPU on four GPUs
batch_size_val = 256  # total: the evaluators run on one GPU with a quarter of it
# One reader makes 400 to 700 samples a second, against the 1100 a GPU trains
# on, and grows to about 3.5 GB of host memory over 24 epochs: six per GPU
# leave room on a 256 GB node.
num_worker = 24
use_wandb = True
wandb_entity = "slac-cross-detector-fms"
wandb_project = "ColliderML"

samples = (
    "ttbar_pu0",
    "dihiggs_pu0",
    "ggf_pu0",
    "zprime_pu0",
    "hidden_valley_pu0",
    "higgs_portal_pu0",
    "pileup_only_pu0",
)

# Keep in step with the base recipes.
wedge_width = 2 * 3.141592653589793 / 16
hit_center = (460.0, 0.0, 0.0)
hit_scale = (330.0, 65.0, 1350.0)
particle_center = (0.0, 0.0, 0.0, 1.4, 0.0, 0.0)
particle_scale = (1.1, 1.65, 0.3, 2.4, 1.8, 1.45)
geometry_file = None

# Species classes: |pdg| of the named ones, then one class for the rest.
pdg_codes = (11, 13, 211, 321, 2212)
pid_names = ("e", "mu", "pi", "K", "p", "other")

model = {
    "type": "SetFlow-v1m3",
    "num_species": len(pid_names),
    "species_loss_weight": 0.5,
}

epoch = 100  # x 1000 steps
eval_every = 5000  # steps between validations and checkpoints
optimizer = {"type": "AdamW", "lr": 1.0e-3, "weight_decay": 0.05}
scheduler = {"max_lr": 1.0e-3}

# Validation metrics sent to Weights & Biases (the log gets all of them).
val_log_keys = (
    # Losses: mean of the four tasks, each task, the vertex columns of the
    # particle loss, the species cross-entropy.
    "loss",
    "loss_recon",
    "loss_recon_vertex",
    "loss_sim",
    "loss_mask",
    "loss_uncond",
    "loss_species",
    # Species of the true particles (model.classify).
    "pid_acc",
    "pid_macro_recall",
    # Particles generated from the hits against the matched true ones.
    "recon_mae_qopt",
    "recon_mae_eta",
    "recon_mae_phi",
    "recon_mae_vertex",
    # Generated hit sets: Frechet distance of their summary features to those
    # of true sets, and the fraction of generated hits on a sensor.
    "sim_fd",
    "uncond_fd",
    "sim_on_surface",
)
probe_log_keys = ("ari", "thing_f1", "rq_track")  # rq_track: F1 of track finding

transform = [
    {"type": "PhiWedgeCrop", "width": wedge_width, "min_layers": 3, "min_pt": 0.5},
    {"type": "ParticleTrackParams", "vertex_scale": (1.0, 1.0, 50.0)},
    {"type": "ParticleSpecies", "pdg_codes": pdg_codes},
    {"type": "Standardize", "key": "coord", "center": hit_center, "scale": hit_scale},
    {
        "type": "Standardize",
        "key": "particle",
        "center": particle_center,
        "scale": particle_scale,
    },
    {
        "type": "SensorSurfaces",
        "width": wedge_width,
        "center": hit_center,
        "scale": hit_scale,
        "geometry_file": geometry_file,
    },
    {"type": "ToTensor"},
    {
        "type": "Collect",
        "keys": (
            "coord",
            "particle",
            "particle_species",
            "instance_particle",
            "sensor",
            "sensor_layer",
            "hit_sensor",
        ),
        "offset_keys_dict": {
            "offset": "coord",
            "particle_offset": "particle",
            "sensor_offset": "sensor",
        },
        "feat_keys": ("coord",),
    },
]

data = {
    "train": {
        "configs": samples,
        "shards": (0, 190),
        "max_events_per_shard": 1000,
        "samples_per_epoch": 1000 * batch_size,
        "transform": transform,
    },
    "val": {
        "configs": samples,
        "shards": (190, 191),
        "max_events_per_shard": 300,
        "interleave": True,
        "max_events": 2048,
        "transform": transform,
    },
}

hooks = [
    {"type": "CheckpointLoader"},
    {"type": "IterationTimer", "warmup_iter": 2},
    {"type": "InformationWriter", "log_frequency": 100},
    {
        "type": "SetFlowEvaluator",
        "every_n_steps": eval_every,
        # Sets are generated for the first 1024 wedges; the other 1024 are the
        # reference of the feature distances.
        "sample_events": 1024,
        "num_steps": 32,
        "hit_scale": hit_scale,
        "particle_scale": particle_scale,
        # The vertex errors are in asinh units (see ParticleTrackParams).
        "particle_names": ("qopt", "eta", "phi", "vx", "vy", "vz"),
        "match_columns": 3,
        "pid_names": pid_names,
        "particle_groups": {"vertex": (3, 6)},
        "log_keys": val_log_keys,
    },
    {
        "type": "PanopticProbeEvaluator",
        "every_n_steps": eval_every,
        "log_keys": probe_log_keys,
    },
    {
        "type": "CheckpointSaver",
        "save_freq": eval_every,
        "evaluator_every_n_steps": eval_every,
    },
]
