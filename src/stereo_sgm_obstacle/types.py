"""Core typed data structures for the stereo-sgm-obstacle pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class StereoCameraParams:
    """Rectified stereo camera intrinsic and extrinsic parameters."""

    fx: float
    fy: float
    cx: float
    cy: float
    baseline_m: float
    width: int
    height: int
    camera_height_m: float = 1.2
    pitch_rad: float = 0.0
    disparity_offset: float = 0.0

    def __post_init__(self) -> None:
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError("Focal lengths fx and fy must be positive.")
        if self.baseline_m <= 0.0:
            raise ValueError("Stereo baseline_m must be positive.")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Image width and height must be positive integers.")
        if self.camera_height_m < 0.0:
            raise ValueError("camera_height_m must be non-negative.")

    @property
    def focal_baseline(self) -> float:
        """Return f_x * B (in pixel-meters) for depth conversion Z = f_x * B / d."""
        return self.fx * self.baseline_m


@dataclass(frozen=True)
class SGMConfig:
    """Configuration for Census matching, Semi-Global Matching, and post-processing."""

    min_disparity: int = 0
    max_disparity: int = 64
    census_window: int = 5
    p1: float = 8.0
    p2: float = 32.0
    num_paths: int = 8
    lrc_threshold: float = 1.0
    uniqueness_ratio: float = 0.05
    subpixel_refinement: bool = True
    median_filter_size: int = 3
    use_lrc: bool = True
    fill_occlusions: bool = True
    adaptive_p2: bool = False
    p2_min: float = 12.0
    gradient_sigma: float = 10.0

    def __post_init__(self) -> None:
        if self.min_disparity < 0:
            raise ValueError("min_disparity must be non-negative.")
        if self.max_disparity <= self.min_disparity:
            raise ValueError("max_disparity must be greater than min_disparity.")
        if self.census_window < 3 or self.census_window % 2 == 0:
            raise ValueError("census_window must be an odd integer >= 3.")
        if self.p1 <= 0.0 or self.p2 < self.p1:
            raise ValueError("SGM penalties must satisfy 0 < p1 <= p2.")
        if self.num_paths not in (4, 8):
            raise ValueError("num_paths must be 4 or 8.")
        if self.lrc_threshold < 0.0:
            raise ValueError("lrc_threshold must be non-negative.")
        if self.uniqueness_ratio < 0.0:
            raise ValueError("uniqueness_ratio must be non-negative.")
        if self.median_filter_size < 1 or self.median_filter_size % 2 == 0:
            raise ValueError("median_filter_size must be an odd integer >= 1.")

    @property
    def num_disparities(self) -> int:
        """Number of discrete disparity hypotheses."""
        return self.max_disparity - self.min_disparity


@dataclass(frozen=True)
class UVDisparityConfig:
    """Configuration for V-disparity ground modeling and U-disparity obstacle extraction."""

    disparity_bin_size: float = 1.0
    ground_inlier_threshold_px: float = 1.5
    ground_margin_disp: float = 1.5
    ground_min_row_ratio: float = 0.35
    u_disparity_threshold: int = 8
    min_obstacle_pixels: int = 60
    min_obstacle_height_m: float = 0.15
    min_depth_m: float = 0.5
    max_depth_m: float = 40.0

    def __post_init__(self) -> None:
        if self.disparity_bin_size <= 0.0:
            raise ValueError("disparity_bin_size must be positive.")
        if self.ground_inlier_threshold_px <= 0.0:
            raise ValueError("ground_inlier_threshold_px must be positive.")
        if self.ground_margin_disp < 0.0:
            raise ValueError("ground_margin_disp must be non-negative.")
        if not (0.0 <= self.ground_min_row_ratio < 1.0):
            raise ValueError("ground_min_row_ratio must be in [0, 1).")
        if self.u_disparity_threshold < 1:
            raise ValueError("u_disparity_threshold must be >= 1.")
        if self.min_obstacle_pixels < 1:
            raise ValueError("min_obstacle_pixels must be >= 1.")
        if self.min_obstacle_height_m < 0.0:
            raise ValueError("min_obstacle_height_m must be non-negative.")
        if self.min_depth_m <= 0.0 or self.max_depth_m <= self.min_depth_m:
            raise ValueError("Depth bounds must satisfy 0 < min_depth_m < max_depth_m.")


@dataclass
class DisparityResult:
    """Output of stereo disparity estimation and left-right consistency filtering."""

    disparity_left: NDArray[np.float32]
    disparity_right: NDArray[np.float32] | None = None
    valid_mask: NDArray[np.bool_] | None = None
    occluded_mask: NDArray[np.bool_] | None = None
    runtime_ms: float = 0.0
    method: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def disparity(self) -> NDArray[np.float32]:
        """Alias for the primary (left-view) disparity map."""
        return self.disparity_left


@dataclass(frozen=True)
class GroundPlaneModel:
    """Linear road/ground profile in V-disparity space: d_ground(v) = slope * v + intercept."""

    slope: float
    intercept: float
    inlier_ratio: float = 0.0
    residual_px: float = 0.0
    valid: bool = True

    def disparity_at_row(self, v: float | NDArray[np.floating[Any]]) -> float | NDArray[np.floating[Any]]:
        """Evaluate expected ground disparity at image row(s) v."""
        return self.slope * v + self.intercept

    @property
    def horizon_v(self) -> float | None:
        """Estimated horizon row where ground disparity reaches zero."""
        if abs(self.slope) < 1e-9:
            return None
        return -self.intercept / self.slope


@dataclass(frozen=True)
class Obstacle3D:
    """Detected 3D obstacle cluster in camera coordinates (X right, Y down, Z forward)."""

    obstacle_id: int
    bbox_2d: tuple[int, int, int, int]  # (u_min, v_min, u_max, v_max)
    center_3d: tuple[float, float, float]  # (X, Y, Z) in meters
    size_3d: tuple[float, float, float]  # (width_m, height_m, depth_m)
    mean_disparity: float
    min_depth_m: float
    max_depth_m: float
    pixel_count: int
    confidence: float = 1.0


@dataclass
class PipelineOutput:
    """End-to-end result of the stereo SGM + U/V-disparity 3D obstacle detection pipeline."""

    disparity: DisparityResult
    v_disparity: NDArray[np.int32] | None = None
    u_disparity: NDArray[np.int32] | None = None
    ground_model: GroundPlaneModel | None = None
    ground_mask: NDArray[np.bool_] | None = None
    obstacle_mask: NDArray[np.bool_] | None = None
    depth_map_m: NDArray[np.float32] | None = None
    points_3d: NDArray[np.float32] | None = None
    obstacles: list[Obstacle3D] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
