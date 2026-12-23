"""Tier-progressive local Computer Vision pipeline (YOLO + ByteTrack + 2D Homography)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from football_hub.core.hardware.schemas import HardwareTier

from .homography import project_points_to_pitch
from .tracking import ByteTrackLite, Detection, cluster_jerseys_kmeans


@dataclass(frozen=True)
class CVPipelineResult:
    """Structured output of Layer 1 Computer Vision feeding Layer 2 deterministic analytics."""

    mode: str
    hardware_tier: int
    frames_processed: int
    unique_tracks: int
    frame_tracks: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "hardware_tier": self.hardware_tier,
            "frames_processed": self.frames_processed,
            "unique_tracks": self.unique_tracks,
            "frame_tracks": self.frame_tracks,
        }


class LocalCVPipeline:
    """Progressive local CV pipeline adapting deterministically to HardwareTier 0..3."""

    def __init__(self, *, tier: HardwareTier = HardwareTier.TIER_2) -> None:
        self.tier = tier
        self._tracker = ByteTrackLite()

    @property
    def mode(self) -> str:
        if self.tier == HardwareTier.TIER_0:
            return "qualitative_frame_sampling"
        if self.tier == HardwareTier.TIER_1:
            return "lightweight_cv_sampling"
        if self.tier == HardwareTier.TIER_2:
            return "standard_cv_tracking"
        return "full_cv_tracking_2d"

    def process_detection_sequence(
        self,
        frames_detections: list[dict[str, Any]],
        *,
        homography: np.ndarray | None = None,
    ) -> CVPipelineResult:
        """Track players across frames, cluster jerseys, and project to 2D pitch coordinates.

        Each frame entry: {"frame_index": int, "timestamp_s": float, "detections": list[Detection]}
        """
        if self.tier == HardwareTier.TIER_0:
            return CVPipelineResult(
                mode=self.mode,
                hardware_tier=int(self.tier),
                frames_processed=len(frames_detections),
                unique_tracks=0,
                frame_tracks=[],
            )

        self._tracker = ByteTrackLite()
        frame_tracks: list[dict[str, Any]] = []
        seen_ids: set[int] = set()

        for frame in frames_detections:
            dets: list[Detection] = list(frame.get("detections") or [])
            tracked = self._tracker.update(dets)

            rgb_list = [
                det.jersey_rgb if det.jersey_rgb is not None else (128.0, 128.0, 128.0)
                for _tid, det in tracked
            ]
            clusters = cluster_jerseys_kmeans(rgb_list) if rgb_list else []

            foot_uv = [det.foot_point for _tid, det in tracked]
            if homography is not None and foot_uv:
                pitch_xy = project_points_to_pitch(foot_uv, homography, clip_to_pitch=True)
            else:
                pitch_xy = np.asarray(foot_uv, dtype=np.float64) if foot_uv else np.empty((0, 2))

            players_out: list[dict[str, Any]] = []
            for idx, (tid, det) in enumerate(tracked):
                seen_ids.add(tid)
                px = float(pitch_xy[idx, 0]) if len(pitch_xy) > idx else 0.0
                py = float(pitch_xy[idx, 1]) if len(pitch_xy) > idx else 0.0
                players_out.append(
                    {
                        "track_id": tid,
                        "team_cluster": clusters[idx] if idx < len(clusters) else "team_a",
                        "pitch_x": round(px, 2),
                        "pitch_y": round(py, 2),
                        "confidence": round(det.confidence, 3),
                    }
                )

            frame_tracks.append(
                {
                    "frame_index": int(frame.get("frame_index") or 0),
                    "timestamp_s": float(frame.get("timestamp_s") or 0.0),
                    "players": players_out,
                }
            )

        return CVPipelineResult(
            mode=self.mode,
            hardware_tier=int(self.tier),
            frames_processed=len(frames_detections),
            unique_tracks=len(seen_ids),
            frame_tracks=frame_tracks,
        )
