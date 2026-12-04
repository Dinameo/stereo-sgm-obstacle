"""Pure mathematical stereo vision (Census + SGM + U/V-Disparity) for 3D obstacle detection."""

from stereo_sgm_obstacle.baseline import compute_sad_disparity, compute_ssd_disparity
from stereo_sgm_obstacle.config import (
    PipelineConfig,
    default_real_camera,
    default_real_config,
    default_sgm_config,
    default_synthetic_camera,
    default_synthetic_config,
    default_uv_config,
)
from stereo_sgm_obstacle.metrics import evaluate_disparity, evaluate_segmentation
from stereo_sgm_obstacle.synthetic import (
    SyntheticObstacleSpec,
    SyntheticScene,
    default_obstacle_specs,
    default_synthetic_scene_camera,
    generate_synthetic_scene,
    save_synthetic_scene,
)
from stereo_sgm_obstacle.types import (
    DisparityResult,
    GroundPlaneModel,
    Obstacle3D,
    PipelineOutput,
    SGMConfig,
    StereoCameraParams,
    UVDisparityConfig,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "StereoCameraParams",
    "SGMConfig",
    "UVDisparityConfig",
    "DisparityResult",
    "GroundPlaneModel",
    "Obstacle3D",
    "PipelineOutput",
    "PipelineConfig",
    "default_synthetic_camera",
    "default_real_camera",
    "default_sgm_config",
    "default_uv_config",
    "default_synthetic_config",
    "default_real_config",
    "SyntheticObstacleSpec",
    "SyntheticScene",
    "default_synthetic_scene_camera",
    "default_obstacle_specs",
    "generate_synthetic_scene",
    "save_synthetic_scene",
    "compute_sad_disparity",
    "compute_ssd_disparity",
    "evaluate_disparity",
    "evaluate_segmentation",
]
