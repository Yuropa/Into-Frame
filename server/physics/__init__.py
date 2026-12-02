"""Reference physics for a built scene: a wind field, a water height field and mass-spring
skeletons (numpy only). Unity's compute shaders (Into Frame/Assets/Simulation Client/Resources/
IntoFramePhysics/) run the same steps in the same order with the same constants; the bundle's
`physics` section (docs/viewer/FORMAT.md) carries the numbers both read.

Frame: the bundle's GL frame (+Y up, metres, seconds). Grids are indexed [iz, ix]; cell (iz, ix)
has its centre at (x0 + (ix + 0.5) dx, z0 + (iz + 0.5) dx).
"""
from .wind import WindParams, WindField, SwayResponse, log_profile   # noqa: F401
from .water import WaterParams, WaterField, FloatingBody      # noqa: F401
from .skeleton import Skeleton, prior_skeleton, modal_reduce  # noqa: F401
