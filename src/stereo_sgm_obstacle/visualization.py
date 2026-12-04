"""High-DPI matplotlib visualization generator for stereo-sgm-obstacle verification assets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from stereo_sgm_obstacle.baseline import compute_sad_disparity
from stereo_sgm_obstacle.datasets import MiddleburyScene, load_middlebury_2003_scene
from stereo_sgm_obstacle.pipeline import run_stereo_obstacle_pipeline
from stereo_sgm_obstacle.sgm import compute_sgm_disparity
from stereo_sgm_obstacle.synthetic import SyntheticScene, generate_synthetic_scene
from stereo_sgm_obstacle.types import SGMConfig, UVDisparityConfig
from stereo_sgm_obstacle.uv_disparity import compute_u_disparity, compute_v_disparity

ASSET_FILENAMES: tuple[str, ...] = (
    "01_stereo_contact_sheet.png",
    "02_disparity_ablation_comparison.png",
    "03_uv_disparity_obstacles_3d.png",
    "04_ablation_metrics_chart.png",
)


def _bgr_to_rgb(img: NDArray[np.uint8]) -> NDArray[np.uint8]:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _lookup_metric(
    results: list[dict[str, Any]],
    scene: str,
    method: str,
) -> dict[str, Any] | None:
    for row in results:
        if row.get("scene") == scene and row.get("method") == method:
            return row
    return None


def _plot_contact_sheet(
    scenes: list[tuple[str, NDArray[np.uint8], NDArray[np.uint8], NDArray[np.float32], NDArray[np.bool_]]],
    out_path: Path,
    dpi: int = 160,
) -> Path:
    n_rows = len(scenes)
    fig, axes = plt.subplots(n_rows, 3, figsize=(13.5, 3.1 * n_rows), dpi=dpi)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (name, left, right, gt_disp, valid) in enumerate(scenes):
        ax_l, ax_r, ax_d = axes[r]

        if left.ndim == 2:
            ax_l.imshow(left, cmap="gray", vmin=0, vmax=255)
            ax_r.imshow(right, cmap="gray", vmin=0, vmax=255)
        else:
            ax_l.imshow(_bgr_to_rgb(left))
            ax_r.imshow(_bgr_to_rgb(right))

        disp_plot = np.where(valid, gt_disp, np.nan)
        vmax = float(np.nanpercentile(disp_plot, 99.0)) if np.any(valid) else 64.0
        im = ax_d.imshow(disp_plot, cmap="turbo", vmin=0.0, vmax=max(vmax, 1.0))
        cbar = fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.04)
        cbar.set_label("Disparity (px)", fontsize=8)

        ax_l.set_title(f"{name} — Left", fontsize=10, fontweight="bold")
        ax_r.set_title(f"{name} — Right", fontsize=10, fontweight="bold")
        ax_d.set_title(f"{name} — GT Disparity", fontsize=10, fontweight="bold")

        for ax in (ax_l, ax_r, ax_d):
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "stereo-sgm-obstacle: Synthetic & Real Middlebury 2003 Stereo Contact Sheet",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def _plot_disparity_ablation_comparison(
    comp_items: list[tuple[str, NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]],
    results: list[dict[str, Any]],
    out_path: Path,
    dpi: int = 160,
) -> Path:
    n_rows = len(comp_items)
    fig, axes = plt.subplots(n_rows, 4, figsize=(16.5, 3.3 * n_rows), dpi=dpi)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    full_method = "Census + SGM + LRC + Subpixel + UV-Disparity"

    for r, (scene_name, gt_disp, sad_disp, full_disp, valid) in enumerate(comp_items):
        ax_gt, ax_sad, ax_full, ax_err = axes[r]
        vmax = float(np.percentile(gt_disp[valid], 99.0)) if np.any(valid) else 64.0
        vmax = max(vmax, 1.0)

        m_sad = _lookup_metric(results, scene_name, "SAD Baseline")
        m_full = _lookup_metric(results, scene_name, full_method)

        sad_note = (
            f"MAE={m_sad['mae_px']:.2f}px, Bad2={m_sad['bad_2_pct']:.1f}%"
            if m_sad
            else ""
        )
        full_note = (
            f"MAE={m_full['mae_px']:.2f}px, Bad2={m_full['bad_2_pct']:.1f}%"
            if m_full
            else ""
        )

        im_gt = ax_gt.imshow(np.where(valid, gt_disp, np.nan), cmap="turbo", vmin=0.0, vmax=vmax)
        ax_sad.imshow(sad_disp, cmap="turbo", vmin=0.0, vmax=vmax)
        ax_full.imshow(full_disp, cmap="turbo", vmin=0.0, vmax=vmax)

        abs_err = np.where(valid, np.abs(full_disp - gt_disp), np.nan)
        im_err = ax_err.imshow(abs_err, cmap="inferno", vmin=0.0, vmax=5.0)

        fig.colorbar(im_gt, ax=ax_gt, fraction=0.046, pad=0.03)
        cbar_e = fig.colorbar(im_err, ax=ax_err, fraction=0.046, pad=0.03)
        cbar_e.set_label("|Err| (px)", fontsize=8)

        ax_gt.set_title(f"{scene_name}\nGround Truth", fontsize=9.5, fontweight="bold")
        ax_sad.set_title(f"SAD Baseline\n{sad_note}", fontsize=9.5)
        ax_full.set_title(f"Full SGM Pipeline\n{full_note}", fontsize=9.5, fontweight="bold")
        ax_err.set_title(f"|Full - GT| Error\n(clipped 0-5 px)", fontsize=9.5)

        for ax in (ax_gt, ax_sad, ax_full, ax_err):
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Disparity Ablation: GT vs. SAD Baseline vs. Full Census+SGM+LRC+Subpixel Pipeline",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def _plot_uv_disparity_and_obstacles(
    synth_scene: SyntheticScene,
    synth_out: Any,
    results: list[dict[str, Any]],
    real_cones: MiddleburyScene | None,
    real_cones_disp: NDArray[np.float32] | None,
    out_path: Path,
    dpi: int = 160,
) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.2), dpi=dpi)

    # (0, 0): V-Disparity + RANSAC ground plane line
    ax = axes[0, 0]
    v_disp = synth_out.v_disparity
    ax.imshow(np.log1p(v_disp.astype(np.float32)), cmap="magma", aspect="auto")
    gm = synth_out.ground_model
    if gm is not None and gm.valid:
        vs = np.arange(v_disp.shape[0], dtype=np.float32)
        ds = gm.disparity_at_row(vs)
        ok = (ds >= 0.0) & (ds < v_disp.shape[1])
        ax.plot(
            ds[ok],
            vs[ok],
            color="cyan",
            linewidth=2.0,
            linestyle="--",
            label=f"RANSAC: d={gm.slope:.3f}v{gm.intercept:+.1f}",
        )
        ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    ax.set_title("V-Disparity & Weighted RANSAC Ground Line\n(synthetic_illum_shift)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Disparity (px)")
    ax.set_ylabel("Image Row v (px)")

    # (0, 1): Ground vs. Obstacle segmentation overlay
    ax = axes[0, 1]
    base_rgb = cv2.cvtColor(synth_scene.left, cv2.COLOR_GRAY2RGB).astype(np.float32)
    overlay = base_rgb.copy()
    if synth_out.ground_mask is not None:
        overlay[synth_out.ground_mask] = 0.65 * overlay[synth_out.ground_mask] + 0.35 * np.array([40, 210, 80])
    if synth_out.obstacle_mask is not None:
        overlay[synth_out.obstacle_mask] = 0.55 * overlay[synth_out.obstacle_mask] + 0.45 * np.array([235, 55, 55])
    ax.imshow(np.clip(overlay, 0, 255).astype(np.uint8))

    row_shift = _lookup_metric(
        results, "synthetic_illum_shift", "Census + SGM + LRC + Subpixel + UV-Disparity"
    )
    seg_note = (
        f"Ground F1={row_shift['ground_f1']:.3f} | Obs F1={row_shift['obstacle_f1']:.3f}"
        if row_shift and row_shift.get("ground_f1") is not None
        else ""
    )
    ax.set_title(f"Ground (Green) vs. Obstacle (Red) Mask\n{seg_note}", fontsize=10, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    # (0, 2): 2D/3D Obstacle bounding boxes on Left view
    ax = axes[0, 2]
    ax.imshow(synth_scene.left, cmap="gray", vmin=0, vmax=255)
    for obs in synth_out.obstacles:
        u1, v1, u2, v2 = obs.bbox_2d
        rect = patches.Rectangle(
            (u1, v1),
            max(u2 - u1, 1),
            max(v2 - v1, 1),
            linewidth=2.0,
            edgecolor="#00E5FF",
            facecolor="none",
        )
        ax.add_patch(rect)
        cx, cy, cz = obs.center_3d
        ax.text(
            u1,
            max(v1 - 4, 8),
            f"ID{obs.obstacle_id}: Z={cz:.2f}m\nX={cx:+.2f}m",
            color="yellow",
            fontsize=7.5,
            fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.65, pad=1.5, edgecolor="none"),
        )
    ax.set_title(
        f"Detected 3D Obstacles ({len(synth_out.obstacles)}/{len(synth_scene.gt_obstacles)} matched)\n"
        f"(synthetic_illum_shift)",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_xticks([])
    ax.set_yticks([])

    # (1, 0): U-Disparity obstacle clusters
    ax = axes[1, 0]
    u_disp = synth_out.u_disparity
    ax.imshow(np.log1p(u_disp.astype(np.float32)), cmap="viridis", aspect="auto")
    ax.set_title("U-Disparity Obstacle Histogram\n(synthetic_illum_shift)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Image Column u (px)")
    ax.set_ylabel("Disparity (px)")

    # (1, 1): Bird's-Eye View (X, Z) 3D localization vs GT
    ax = axes[1, 1]
    if synth_out.points_3d is not None and synth_out.obstacle_mask is not None:
        pts = synth_out.points_3d[synth_out.obstacle_mask]
        valid_pts = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 2]) & (pts[:, 2] < 12.0)
        if np.any(valid_pts):
            step = max(1, int(np.count_nonzero(valid_pts)) // 1500)
            ax.scatter(
                pts[valid_pts][::step, 0],
                pts[valid_pts][::step, 2],
                s=3,
                c="#FF6B6B",
                alpha=0.45,
                label="Obstacle 3D pts",
            )
    for idx, gt in enumerate(synth_scene.gt_obstacles):
        ax.scatter(
            [gt.center_3d[0]],
            [gt.min_depth_m],
            marker="x",
            s=80,
            c="black",
            linewidths=2.0,
            label="GT front center" if idx == 0 else None,
        )
    for idx, det in enumerate(synth_out.obstacles):
        ax.scatter(
            [det.center_3d[0]],
            [det.center_3d[2]],
            marker="o",
            s=65,
            facecolors="none",
            edgecolors="#0077CC",
            linewidths=2.0,
            label="Detected 3D center" if idx == 0 else None,
        )
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(0.0, 9.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Bird's-Eye View (X-Z) 3D Localization\n(GT vs. Detected Centers)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Lateral X (m)")
    ax.set_ylabel("Forward Depth Z (m)")

    # (1, 2): Real Middlebury cones V-Disparity & U-Disparity diagnostic
    ax = axes[1, 2]
    if real_cones is not None and real_cones_disp is not None:
        v_real = compute_v_disparity(real_cones_disp, max_disparity=real_cones.max_disparity)
        u_real = compute_u_disparity(
            real_cones_disp,
            real_cones_disp >= 1.0,
            max_disparity=real_cones.max_disparity,
        )
        # Stack U-disparity (resized in width) or show V-disparity cleanly
        ax.imshow(np.log1p(v_real.astype(np.float32)), cmap="magma", aspect="auto")
        ax.set_title(
            f"Real Middlebury 'cones' V-Disparity\n(Full SGM, U-disp peak={int(u_real.max())})",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xlabel("Disparity (px)")
        ax.set_ylabel("Image Row v (px)")
    else:
        ax.imshow(np.log1p(v_disp.astype(np.float32)), cmap="inferno", aspect="auto")
        ax.set_title("V-Disparity (Synthetic Offline Mode)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Disparity (px)")
        ax.set_ylabel("Image Row v (px)")

    fig.suptitle(
        "U/V-Disparity Ground Plane Modeling, Obstacle Segmentation & 3D Localization (0% AI)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def _plot_ablation_metrics_chart(
    results: list[dict[str, Any]],
    out_path: Path,
    dpi: int = 160,
) -> Path:
    scenes_order: list[str] = []
    methods_order: list[str] = []
    for row in results:
        s = str(row["scene"])
        m = str(row["method"])
        if s not in scenes_order:
            scenes_order.append(s)
        if m not in methods_order:
            methods_order.append(m)

    short_labels = {
        "SAD Baseline": "SAD",
        "Census Block": "Census Block",
        "Census + SGM": "Census+SGM",
        "Census + SGM + LRC + Subpixel + UV-Disparity": "Full Pipeline",
    }
    colors = ["#D65F5F", "#EE854A", "#4878D0", "#2CA02C"]

    metrics_specs = [
        ("mae_px", "MAE (px) — Lower is Better", True),
        ("bad_2_pct", "Bad-2.0 (%) — Lower is Better", False),
        ("bad_3_pct", "Bad-3.0 (%) — Lower is Better", False),
        ("runtime_ms", "CPU Runtime (ms)", False),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5), dpi=dpi)
    x = np.arange(len(scenes_order), dtype=np.float64)
    n_m = max(len(methods_order), 1)
    width = 0.78 / n_m

    for ax, (key, title, use_log) in zip(axes.ravel(), metrics_specs):
        for m_idx, method in enumerate(methods_order):
            vals = []
            for scene in scenes_order:
                row = _lookup_metric(results, scene, method)
                vals.append(float(row[key]) if row and row.get(key) is not None else 0.0)
            offset = (m_idx - (n_m - 1) / 2.0) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                label=short_labels.get(method, method),
                color=colors[m_idx % len(colors)],
                edgecolor="black",
                linewidth=0.5,
            )
            for bar, v in zip(bars, vals):
                lbl = f"{v:.2f}" if key == "mae_px" else (f"{v:.0f}" if key == "runtime_ms" else f"{v:.1f}")
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() * (1.06 if use_log else 1.015),
                    lbl,
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    rotation=0,
                )

        if use_log:
            ax.set_yscale("log")
            ax.set_ylim(0.1, max(35.0, ax.get_ylim()[1] * 1.4))
        else:
            ax.set_ylim(0.0, ax.get_ylim()[1] * 1.16)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(scenes_order, fontsize=9)
        ax.grid(axis="y", linestyle=":", alpha=0.55)
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Quantitative Ablation Study Across Synthetic & Real Middlebury 2003 Benchmarks",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def generate_verification_assets(
    results_json_path: str | Path,
    out_dir: str | Path,
    *,
    data_dir: str | Path | None = None,
    seed: int = 42,
    dpi: int = 160,
) -> list[Path]:
    """Generate all 4 high-DPI verification PNG figures directly from ablation_results.json."""
    res_path = Path(results_json_path)
    if not res_path.is_file():
        raise FileNotFoundError(f"Ablation results JSON not found: {res_path}")

    payload = json.loads(res_path.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = payload.get("results", [])

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    synth_clean = generate_synthetic_scene(seed=seed, noise_std=0.0, right_gain=1.0, right_bias=0.0)
    synth_shift = generate_synthetic_scene(seed=seed, noise_std=1.0, right_gain=1.10, right_bias=10.0)

    real_cones: MiddleburyScene | None = None
    real_teddy: MiddleburyScene | None = None
    if data_dir is not None:
        d_path = Path(data_dir)
        if (d_path / "cones" / "im2.png").is_file():
            real_cones = load_middlebury_2003_scene(d_path, "cones")
        if (d_path / "teddy" / "im2.png").is_file():
            real_teddy = load_middlebury_2003_scene(d_path, "teddy")

    # 1. Contact sheet
    contact_scenes: list[tuple[str, NDArray[np.uint8], NDArray[np.uint8], NDArray[np.float32], NDArray[np.bool_]]] = [
        ("synthetic_clean", synth_clean.left, synth_clean.right, synth_clean.gt_disparity, synth_clean.gt_disparity > 0),
        ("synthetic_illum_shift", synth_shift.left, synth_shift.right, synth_shift.gt_disparity, synth_shift.gt_disparity > 0),
    ]
    if real_cones is not None:
        contact_scenes.append(("middlebury_cones", real_cones.left, real_cones.right, real_cones.gt_disparity, real_cones.valid_mask))
    if real_teddy is not None:
        contact_scenes.append(("middlebury_teddy", real_teddy.left, real_teddy.right, real_teddy.gt_disparity, real_teddy.valid_mask))

    p1 = _plot_contact_sheet(contact_scenes, out_path / ASSET_FILENAMES[0], dpi=dpi)

    # 2. Disparity ablation comparison
    full_cfg = SGMConfig(
        max_disparity=64,
        census_window=5,
        p1=8.0,
        p2=32.0,
        num_paths=8,
        use_lrc=True,
        subpixel_refinement=True,
        fill_occlusions=True,
    )
    sad_shift = compute_sad_disparity(synth_shift.left, synth_shift.right, max_disparity=64, window_size=7)
    out_shift = run_stereo_obstacle_pipeline(
        synth_shift.left, synth_shift.right, synth_shift.camera, full_cfg, UVDisparityConfig(), seed=seed
    )

    comp_items: list[tuple[str, NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]] = [
        (
            "synthetic_illum_shift",
            synth_shift.gt_disparity,
            sad_shift.disparity,
            out_shift.disparity.disparity,
            (synth_shift.gt_ground_mask | synth_shift.gt_obstacle_mask) & (~synth_shift.gt_occluded_mask),
        )
    ]

    real_cones_full_disp: NDArray[np.float32] | None = None
    if real_cones is not None:
        sad_c = compute_sad_disparity(real_cones.left, real_cones.right, max_disparity=64, window_size=7)
        full_c = compute_sgm_disparity(real_cones.left, real_cones.right, full_cfg)
        real_cones_full_disp = full_c.disparity
        comp_items.append(
            ("middlebury_cones", real_cones.gt_disparity, sad_c.disparity, full_c.disparity, real_cones.valid_mask)
        )
    if real_teddy is not None:
        sad_t = compute_sad_disparity(real_teddy.left, real_teddy.right, max_disparity=64, window_size=7)
        full_t = compute_sgm_disparity(real_teddy.left, real_teddy.right, full_cfg)
        comp_items.append(
            ("middlebury_teddy", real_teddy.gt_disparity, sad_t.disparity, full_t.disparity, real_teddy.valid_mask)
        )

    p2 = _plot_disparity_ablation_comparison(comp_items, results, out_path / ASSET_FILENAMES[1], dpi=dpi)

    # 3. U/V-Disparity & 3D Obstacles
    p3 = _plot_uv_disparity_and_obstacles(
        synth_shift,
        out_shift,
        results,
        real_cones,
        real_cones_full_disp,
        out_path / ASSET_FILENAMES[2],
        dpi=dpi,
    )

    # 4. Ablation metrics chart
    p4 = _plot_ablation_metrics_chart(results, out_path / ASSET_FILENAMES[3], dpi=dpi)

    return [p1, p2, p3, p4]
