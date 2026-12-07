"""SetFlow on ColliderML wedges with the detector's sensors as an input.

Same data and transformer as ``setflow-v1m1-ttbar-pu0-wedge16-hilbert.py``.
Every sample also lists the tracker sensors that its wedge can see, as flat
rectangles (``SensorSurfaces``). The model (``SetFlow-v1m2``) pulls the hits
it predicts onto those sensors (``sensor_pointer``) and tells every hit token
where its nearest sensors are (``sensor_features``). The hit loss carries the
pointer's weight cap and its cross-entropy, so the training loss is not
comparable with the ``SetFlow-v1m1`` recipes; compare on the sampled
``val/*`` metrics, which here also measure how far generated hits are from
the sensors.

The sensor file is written once by

    python -m pimm.datasets.preprocessing.colliderml_surfaces $COLLIDERML_DATA_DIR

``model.sensor_pointer=False model.sensor_features=False`` gives
``SetFlow-v1m1`` on the same data and metrics, for comparisons.
"""

_base_ = ["./setflow-v1m1-ttbar-pu0-wedge16-hilbert.py"]

# Keep in step with the base recipe.
wedge_width = 2 * 3.141592653589793 / 16
hit_center = (460.0, 0.0, 0.0)
hit_scale = (330.0, 65.0, 1350.0)
particle_center = (0.0, 0.0, 0.0, 1.4, 0.0, 0.0)
particle_scale = (1.1, 1.65, 0.3, 2.4, 1.8, 1.45)

# None reads $COLLIDERML_DATA_DIR/derived/odd_tracker_surfaces.npz.
geometry_file = None

model = {
    "type": "SetFlow-v1m2",
    "sensor_pointer": True,
    "pointer_candidates": 16,
    "sensor_features": True,
    "metric_scale": hit_scale,
}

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
    # About 1600 sensors per wedge, in the coordinates of the standardised hits.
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

data = {"train": {"transform": transform}, "val": {"transform": transform}}
