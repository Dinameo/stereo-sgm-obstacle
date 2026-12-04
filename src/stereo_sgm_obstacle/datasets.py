"""Automatic downloader, SHA-256 verifier, and loader for Middlebury Stereo 2003 datasets."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence
import urllib.request

import cv2
import numpy as np
from numpy.typing import NDArray

MIDDLEBURY_2003_BASE_URL = "https://vision.middlebury.edu/stereo/data/scenes2003/newdata"
MIDDLEBURY_2003_FILES: tuple[str, ...] = ("im2.png", "im6.png", "disp2.png", "disp6.png")
MIDDLEBURY_2003_SCENES: tuple[str, ...] = ("cones", "teddy")
MIDDLEBURY_2003_CITATION = (
    "Middlebury Stereo Datasets — permission granted to use and publish images & "
    "disparity maps with citation: D. Scharstein and R. Szeliski, "
    "'High-Accuracy Stereo Depth Maps Using Structured Light,' IEEE CVPR 2003."
)


@dataclass
class MiddleburyScene:
    """Loaded Middlebury Stereo 2003 quarter-size scene with decoded ground-truth disparity."""

    name: str
    left: NDArray[np.uint8]
    right: NDArray[np.uint8]
    gt_disparity: NDArray[np.float32]
    valid_mask: NDArray[np.bool_]
    max_disparity: int = 64
    scale_factor: float = 4.0


def compute_file_sha256(path: str | Path) -> str:
    """Compute hexadecimal SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_unique_sha256(file_hashes: dict[str, str]) -> bool:
    """Verify all downloaded files have non-empty, strictly unique SHA-256 digests."""
    if not file_hashes:
        raise ValueError("No files provided for SHA-256 uniqueness verification.")
    seen: dict[str, str] = {}
    duplicates: list[str] = []
    for rel_path, digest in file_hashes.items():
        if not digest or len(digest) != 64:
            raise ValueError(f"Invalid SHA-256 digest for {rel_path}: {digest!r}")
        if digest in seen:
            duplicates.append(f"{rel_path} duplicates {seen[digest]} ({digest})")
        else:
            seen[digest] = rel_path
    if duplicates:
        raise ValueError("Duplicate SHA-256 hashes detected: " + "; ".join(duplicates))
    return True


def _download_file(url: str, dest: Path, timeout_s: float = 30.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "stereo-sgm-obstacle/0.1.0 (+https://github.com/Dinameo/stereo-sgm-obstacle)"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = resp.read()
    if not data:
        raise RuntimeError(f"Downloaded empty response from {url}")
    dest.write_bytes(data)


def download_middlebury_2003(
    out_dir: str | Path,
    scenes: Sequence[str] = MIDDLEBURY_2003_SCENES,
    *,
    force: bool = False,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Download Middlebury 2003 stereo scenes, verify PNG integrity & unique SHA-256, and save manifest."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    file_hashes: dict[str, str] = {}

    for scene in scenes:
        if scene not in MIDDLEBURY_2003_SCENES:
            raise ValueError(f"Unsupported Middlebury 2003 scene: {scene!r}")
        scene_dir = root / scene
        scene_dir.mkdir(parents=True, exist_ok=True)

        for filename in MIDDLEBURY_2003_FILES:
            url = f"{MIDDLEBURY_2003_BASE_URL}/{scene}/{filename}"
            dest = scene_dir / filename
            if force or not dest.is_file() or dest.stat().st_size == 0:
                _download_file(url, dest, timeout_s=timeout_s)

            img = cv2.imread(str(dest), cv2.IMREAD_UNCHANGED)
            if img is None or img.size == 0:
                raise RuntimeError(f"Downloaded file is not a valid PNG image: {dest}")

            sha256 = compute_file_sha256(dest)
            rel_key = f"{scene}/{filename}"
            file_hashes[rel_key] = sha256
            entries.append(
                {
                    "scene": scene,
                    "file": filename,
                    "relative_path": rel_key,
                    "url": url,
                    "bytes": dest.stat().st_size,
                    "shape": list(img.shape),
                    "dtype": str(img.dtype),
                    "sha256": sha256,
                }
            )

    verify_unique_sha256(file_hashes)

    manifest: dict[str, Any] = {
        "dataset": "Middlebury Stereo 2003 (Quarter-size 450x375)",
        "disparity_scale": 4.0,
        "unknown_disparity_value": 0,
        "max_disparity": 64,
        "license_and_citation": MIDDLEBURY_2003_CITATION,
        "total_files": len(entries),
        "unique_sha256_count": len(set(file_hashes.values())),
        "files": entries,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def decode_middlebury_2003_disparity(raw_disp: NDArray[np.unsignedinteger]) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Decode raw Middlebury 2003 disp2.png uint8 array (scale=4.0, 0=unknown)."""
    arr = np.asarray(raw_disp)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D disparity image, got shape {arr.shape}.")
    valid_mask = arr > 0
    gt_disparity = arr.astype(np.float32) / 4.0
    return gt_disparity, valid_mask


def load_middlebury_2003_scene(data_dir: str | Path, scene_name: str) -> MiddleburyScene:
    """Load im2.png, im6.png, and decoded disp2.png for a Middlebury 2003 scene."""
    scene_dir = Path(data_dir) / scene_name
    left_path = scene_dir / "im2.png"
    right_path = scene_dir / "im6.png"
    disp_path = scene_dir / "disp2.png"

    for p in (left_path, right_path, disp_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing Middlebury 2003 file: {p}")

    left = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
    right = cv2.imread(str(right_path), cv2.IMREAD_COLOR)
    raw_disp = cv2.imread(str(disp_path), cv2.IMREAD_UNCHANGED)
    if left is None or right is None or raw_disp is None:
        raise RuntimeError(f"Failed to decode Middlebury 2003 images in {scene_dir}")
    if raw_disp.ndim == 3:
        raw_disp = raw_disp[:, :, 0]

    gt_disparity, valid_mask = decode_middlebury_2003_disparity(raw_disp)
    return MiddleburyScene(
        name=f"middlebury_{scene_name}",
        left=left,
        right=right,
        gt_disparity=gt_disparity,
        valid_mask=valid_mask,
        max_disparity=64,
        scale_factor=4.0,
    )
