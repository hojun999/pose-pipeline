"""
Convert pose pipeline output to COLMAP text format for 3DGS training.

Output files:
    sparse/0/cameras.txt   — PINHOLE intrinsics per image
    sparse/0/images.txt    — camera-to-world extrinsics per image
    sparse/0/points3D.txt  — 3D point cloud (XYZ + RGB + error placeholder)

Usage:
    from colmap_bridge.export import export_colmap

    export_colmap(
        out_dir="scene/sparse/0",
        poses=result["poses"],           # list of (4,4) lists, world←camera
        intrinsics=result["intrinsics"], # list of [fx, fy, cx, cy]
        point_maps=result["point_maps"], # list of (H, W, 3) lists
        image_names=["frame_0000.jpg", ...],
        image_wh=(518, 378),
    )
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np


def export_colmap(
    out_dir: str | Path,
    poses: Sequence,
    intrinsics: Sequence,
    point_maps: Sequence,
    image_names: Sequence[str],
    image_wh: tuple[int, int],
    conf_maps: Sequence | None = None,
    conf_threshold: float = 0.5,
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    _write_cameras(out, intrinsics, image_wh)
    _write_images(out, poses, image_names)
    _write_points3d(out, point_maps, conf_maps, conf_threshold)


# ------------------------------------------------------------------
# cameras.txt
# ------------------------------------------------------------------

def _write_cameras(out: Path, intrinsics: Sequence, image_wh: tuple[int, int]) -> None:
    w, h = image_wh
    lines = ["# Camera list with one line of data per camera:\n",
             "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"]

    # One camera model per unique intrinsic.
    # Simplification: treat each frame as its own camera (variable intrinsics).
    for cam_id, K in enumerate(intrinsics, start=1):
        fx, fy, cx, cy = K
        lines.append(f"{cam_id} PINHOLE {w} {h} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}\n")

    (out / "cameras.txt").write_text("".join(lines))


# ------------------------------------------------------------------
# images.txt
# ------------------------------------------------------------------

def _write_images(out: Path, poses: Sequence, image_names: Sequence[str]) -> None:
    """
    COLMAP images.txt format:
        IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
        POINTS2D[] as (X, Y, POINT3D_ID)
    """
    lines = ["# Image list with two lines of data per image:\n",
             "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n",
             "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"]

    for img_id, (c2w, name) in enumerate(zip(poses, image_names), start=1):
        c2w = np.array(c2w)  # (4, 4) world←camera
        # COLMAP stores camera←world (inverse of c2w)
        w2c = np.linalg.inv(c2w)
        R = w2c[:3, :3]
        t = w2c[:3, 3]
        qw, qx, qy, qz = _rot_to_quat(R)
        tx, ty, tz = t
        cam_id = img_id  # one camera per image
        lines.append(
            f"{img_id} {qw:.9f} {qx:.9f} {qy:.9f} {qz:.9f} "
            f"{tx:.9f} {ty:.9f} {tz:.9f} {cam_id} {name}\n"
        )
        lines.append("\n")  # empty POINTS2D line

    (out / "images.txt").write_text("".join(lines))


# ------------------------------------------------------------------
# points3D.txt
# ------------------------------------------------------------------

def _write_points3d(
    out: Path,
    point_maps: Sequence,
    conf_maps: Sequence | None,
    conf_threshold: float,
) -> None:
    """
    Merge per-frame point maps into a global point cloud.
    Each valid 3D point becomes one row.
    """
    lines = ["# 3D point list with one line of data per point:\n",
             "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n"]

    pt_id = 1
    for frame_idx, pm in enumerate(point_maps):
        pts = np.array(pm).reshape(-1, 3)  # (H*W, 3)

        if conf_maps is not None and frame_idx < len(conf_maps):
            conf = np.array(conf_maps[frame_idx]).reshape(-1)
            mask = conf > conf_threshold
        else:
            # Filter out points at the origin (unprojected invalids)
            mask = np.linalg.norm(pts, axis=1) > 1e-6

        pts = pts[mask]

        for x, y, z in pts:
            # RGB and reprojection error are placeholders (no colour available here)
            lines.append(f"{pt_id} {x:.6f} {y:.6f} {z:.6f} 128 128 128 0.0\n")
            pt_id += 1

    (out / "points3D.txt").write_text("".join(lines))


# ------------------------------------------------------------------
# Quaternion helper
# ------------------------------------------------------------------

def _rot_to_quat(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert 3×3 rotation matrix to (qw, qx, qy, qz)."""
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (R[2, 1] - R[1, 2]) * s
        qy = (R[0, 2] - R[2, 0]) * s
        qz = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    return float(qw), float(qx), float(qy), float(qz)
