"""SetFlow on ColliderML wedges with optimal-transport paired noise.

Same as ``setflow-v1m1-ttbar-pu0-wedge16.py``, except that every hit and
particle starts its flow from the noise vector matched to it (``PairedNoise``)
instead of from independent noise. The flow loss is then on a different scale
(much lower), so compare the two recipes on the sampled ``val/*`` metrics.
"""

_base_ = ["./setflow-v1m1-ttbar-pu0-wedge16.py"]

# The matching runs in the data workers, about 5 ms per wedge.
num_worker = 24

# Keep in step with the base recipe.
wedge_width = 2 * 3.141592653589793 / 16
hit_center = (460.0, 0.0, 0.0)
hit_scale = (330.0, 65.0, 1350.0)
particle_center = (0.0, 0.0, 0.0, 1.4, 0.0, 0.0)
particle_scale = (1.1, 1.65, 0.3, 2.4, 1.8, 1.45)

transform = [
    {"type": "PhiWedgeCrop", "width": wedge_width, "min_layers": 3, "min_pt": 0.5},
    {"type": "ParticleTrackParams", "vertex_scale": (1.0, 1.0, 50.0)},
    {"type": "Standardize", "key": "coord", "center": hit_center, "scale": hit_scale},
    {
        "type": "Standardize",
        "key": "particle",
        "center": particle_center,
        "scale": particle_scale,
    },
    {"type": "PairedNoise", "key": "coord", "out_key": "hit_noise"},
    {"type": "PairedNoise", "key": "particle", "out_key": "particle_noise"},
    {"type": "ToTensor"},
    {
        "type": "Collect",
        "keys": (
            "coord",
            "particle",
            "instance_particle",
            "hit_noise",
            "particle_noise",
        ),
        "offset_keys_dict": {"offset": "coord", "particle_offset": "particle"},
        "feat_keys": ("coord",),
    },
]

data = {"train": {"transform": transform}, "val": {"transform": transform}}
