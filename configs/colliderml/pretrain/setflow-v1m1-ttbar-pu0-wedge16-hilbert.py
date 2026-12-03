"""SetFlow on ColliderML wedges with hits ordered along a Hilbert curve.

Same as ``setflow-v1m1-ttbar-pu0-wedge16.py``, except that every hit token is
told its position along a Hilbert curve through the hits of its sample, so a
noisy target knows which hit it is to become. The flow loss is not comparable
with the unordered recipe; compare on the sampled ``val/*`` metrics.
"""

_base_ = ["./setflow-v1m1-ttbar-pu0-wedge16.py"]

model = dict(hit_order="hilbert")
