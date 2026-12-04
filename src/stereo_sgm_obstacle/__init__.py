"""Pure mathematical stereo vision (Census + SGM + U/V-Disparity) for 3D obstacle detection."""

from stereo_sgm_obstacle.baseline import compute_sad_disparity, compute_ssd_disparity
from stereo_sgm_obstacle.census import (
    LUT16,
    compute_census_block_disparity,
    compute_census_transform,
    compute_hamming_cost_volume,
    derive_right_cost_volume,
)
from stereo_sgm_obstacle.config import (
    PipelineConfig,
    default_real_camera,
    default_real_config,
    default_sgm_config,
    default_synthetic_camera,
    default_synthetic_config,
    default_uv_config,
)
from stereo_sgm_obstacle.datasets import (
    MiddleburyScene,
    compute_file_sha256,
    decode_middlebury_2003_disparity,
    download_middlebury_2003,
    load_middlebury_2003_scene,
    verify_unique_sha256,
)
from stereo_sgm_obstacle.evaluation import (
    CSV_COLUMNS,
    AblationRow,
    run_ablation_suite,
    save_ablation_results,
)
from stereo_sgm_obstacle.metrics import evaluate_disparity, evaluate_segmentation
from stereo_sgm_obstacle.pipeline import run_stereo_obstacle_pipeline
from stereo_sgm_obstacle.rectification import (
    RectificationResult,
    rectify_stereo_pair,
    triangulate_disparity,
)
from stereo_sgm_obstacle.sgm import (
    aggregate_sgm_cost,
    compute_sgm_disparity,
    fill_occlusions,
    left_right_consistency_check,
    wta_disparity,
)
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
from stereo_sgm_obstacle.uv_disparity import (
    compute_u_disparity,
    compute_v_disparity,
    detect_obstacles_3d,
    fit_ground_plane_v_disparity,
    segment_ground_and_obstacles,
)
from stereo_sgm_obstacle.visualization import ASSET_FILENAMES, generate_verification_assets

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
    "RectificationResult",
    "rectify_stereo_pair",
    "triangulate_disparity",
    "LUT16",
    "compute_census_transform",
    "compute_hamming_cost_volume",
    "derive_right_cost_volume",
    "compute_census_block_disparity",
    "aggregate_sgm_cost",
    "wta_disparity",
    "left_right_consistency_check",
    "fill_occlusions",
    "compute_sgm_disparity",
    "compute_v_disparity",
    "fit_ground_plane_v_disparity",
    "segment_ground_and_obstacles",
    "compute_u_disparity",
    "detect_obstacles_3d",
    "run_stereo_obstacle_pipeline",
    "MiddleburyScene",
    "compute_file_sha256",
    "verify_unique_sha256",
    "decode_middlebury_2003_disparity",
    "download_middlebury_2003",
    "load_middlebury_2003_scene",
    "CSV_COLUMNS",
    "AblationRow",
    "run_ablation_suite",
    "save_ablation_results",
    "ASSET_FILENAMES",
    "generate_verification_assets",
]
