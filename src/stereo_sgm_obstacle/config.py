"""Default configurations for synthetic and real rectified stereo scenes."""

from __future__ import annotations

from dataclasses import dataclass

from stereo_sgm_obstacle.types import SGMConfig, StereoCameraParams, UVDisparityConfig


@dataclass(frozen=True)
class PipelineConfig:
    """Composite configuration bundling camera, SGM, and U/V-disparity parameters."""

    camera: StereoCameraParams
    sgm: SGMConfig
    uv_disparity: UVDisparityConfig


def default_synthetic_camera() -> StereoCameraParams:
    """Return default stereo camera parameters for synthetic benchmark scenes."""
    return StereoCameraParams(
        fx=320.0,
        fy=320.0,
        cx=160.0,
        cy=120.0,
        baseline_m=0.20,
        width=320,
        height=240,
        camera_height_m=1.20,
        pitch_rad=0.0,
    )


def default_real_camera() -> StereoCameraParams:
    """Return default rectified stereo camera parameters for real-world scenes (KITTI/Middlebury scale)."""
    return StereoCameraParams(
        fx=721.5377,
        fy=721.5377,
        cx=609.5593,
        cy=172.8540,
        baseline_m=0.5327,
        width=1242,
        height=375,
        camera_height_m=1.65,
        pitch_rad=0.0,
    )


def default_sgm_config(*, real: bool = False) -> SGMConfig:
    """Return default SGM configuration tuned for synthetic or real stereo pairs."""
    if real:
        return SGMConfig(
            min_disparity=0,
            max_disparity=128,
            census_window=5,
            p1=10.0,
            p2=40.0,
            num_paths=8,
            lrc_threshold=1.5,
            uniqueness_ratio=0.05,
            subpixel_refinement=True,
            median_filter_size=3,
        )
    return SGMConfig(
        min_disparity=0,
        max_disparity=64,
        census_window=5,
        p1=8.0,
        p2=32.0,
        num_paths=8,
        lrc_threshold=1.0,
        uniqueness_ratio=0.05,
        subpixel_refinement=True,
        median_filter_size=3,
    )


def default_uv_config(*, real: bool = False) -> UVDisparityConfig:
    """Return default U/V-disparity obstacle detection configuration."""
    if real:
        return UVDisparityConfig(
            disparity_bin_size=1.0,
            ground_inlier_threshold_px=2.0,
            ground_margin_disp=2.0,
            ground_min_row_ratio=0.45,
            u_disparity_threshold=12,
            min_obstacle_pixels=120,
            min_obstacle_height_m=0.25,
            min_depth_m=1.0,
            max_depth_m=60.0,
        )
    return UVDisparityConfig(
        disparity_bin_size=1.0,
        ground_inlier_threshold_px=1.5,
        ground_margin_disp=1.5,
        ground_min_row_ratio=0.35,
        u_disparity_threshold=8,
        min_obstacle_pixels=60,
        min_obstacle_height_m=0.15,
        min_depth_m=0.5,
        max_depth_m=30.0,
    )


def default_synthetic_config() -> PipelineConfig:
    """Return a complete default PipelineConfig for synthetic scenes."""
    return PipelineConfig(
        camera=default_synthetic_camera(),
        sgm=default_sgm_config(real=False),
        uv_disparity=default_uv_config(real=False),
    )


def default_real_config() -> PipelineConfig:
    """Return a complete default PipelineConfig for real stereo scenes."""
    return PipelineConfig(
        camera=default_real_camera(),
        sgm=default_sgm_config(real=True),
        uv_disparity=default_uv_config(real=True),
    )
