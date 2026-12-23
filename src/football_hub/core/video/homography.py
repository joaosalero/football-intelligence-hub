"""2D pitch homography (DLT via SVD) mapping broadcast pixels to 105m x 68m FIFA coordinates."""

from __future__ import annotations

import numpy as np


PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0


def compute_homography_dlt(
    image_points: list[tuple[float, float]] | np.ndarray,
    pitch_points: list[tuple[float, float]] | np.ndarray,
) -> np.ndarray:
    """Solve 3x3 planar homography H (pixel -> pitch meters) via normalized DLT + SVD.

    Requires at least 4 non-collinear point correspondences.
    """
    src = np.asarray(image_points, dtype=np.float64)
    dst = np.asarray(pitch_points, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 4:
        raise ValueError("São necessárias pelo menos 4 correspondências (u,v) -> (x,y) válidas.")

    rows = []
    for (u, v), (x, y) in zip(src, dst, strict=True):
        rows.append([-u, -v, -1.0, 0.0, 0.0, 0.0, u * x, v * x, x])
        rows.append([0.0, 0.0, 0.0, -u, -v, -1.0, u * y, v * y, y])

    a_mat = np.asarray(rows, dtype=np.float64)
    _u, _s, vt = np.linalg.svd(a_mat)
    h = vt[-1].reshape(3, 3)
    if abs(h[2, 2]) > 1e-12:
        h = h / h[2, 2]
    return h


def project_points_to_pitch(
    points_uv: list[tuple[float, float]] | np.ndarray,
    homography: np.ndarray,
    *,
    clip_to_pitch: bool = True,
) -> np.ndarray:
    """Project (N, 2) image pixel coordinates onto 2D FIFA pitch meters (105 x 68)."""
    pts = np.asarray(points_uv, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 2)

    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    homog = np.hstack([pts, ones])
    projected = homog @ homography.T
    denom = np.where(np.abs(projected[:, 2:3]) > 1e-12, projected[:, 2:3], 1e-12)
    xy = projected[:, :2] / denom
    if clip_to_pitch:
        xy[:, 0] = np.clip(xy[:, 0], 0.0, PITCH_LENGTH_M)
        xy[:, 1] = np.clip(xy[:, 1], 0.0, PITCH_WIDTH_M)
    return xy


def reprojection_rmse(
    image_points: list[tuple[float, float]] | np.ndarray,
    pitch_points: list[tuple[float, float]] | np.ndarray,
    homography: np.ndarray,
) -> float:
    """Compute root-mean-square reprojection error in meters."""
    pred = project_points_to_pitch(image_points, homography, clip_to_pitch=False)
    target = np.asarray(pitch_points, dtype=np.float64)
    return float(np.sqrt(np.mean(np.sum((pred - target) ** 2, axis=1))))
