"""Local video preprocessing and progressive Computer Vision (Phase 6)."""

from __future__ import annotations

from .cv_pipeline import CVPipelineResult, LocalCVPipeline
from .homography import (
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    compute_homography_dlt,
    project_points_to_pitch,
    reprojection_rmse,
)
from .tracking import ByteTrackLite, Detection, cluster_jerseys_kmeans, compute_iou

__all__ = [
    "PITCH_LENGTH_M",
    "PITCH_WIDTH_M",
    "ByteTrackLite",
    "CVPipelineResult",
    "Detection",
    "LocalCVPipeline",
    "cluster_jerseys_kmeans",
    "compute_homography_dlt",
    "compute_iou",
    "project_points_to_pitch",
    "reprojection_rmse",
]
