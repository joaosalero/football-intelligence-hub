"""Deterministic ByteTrack-style multi-object tracker and K-Means jersey color clustering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    """Single player/ball bounding box detection."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int = 0
    jersey_rgb: tuple[float, float, float] | None = None

    @property
    def foot_point(self) -> tuple[float, float]:
        x1, _y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) * 0.5, y2)


@dataclass
class _TrackState:
    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    jersey_rgb: tuple[float, float, float] | None
    missed_frames: int = 0


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


class ByteTrackLite:
    """Deterministic two-stage (high-conf + low-conf) IoU multi-object tracker."""

    def __init__(
        self,
        *,
        high_thresh: float = 0.5,
        low_thresh: float = 0.15,
        iou_thresh: float = 0.25,
        max_missed_frames: int = 15,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_thresh = iou_thresh
        self.max_missed_frames = max_missed_frames
        self._next_id = 1
        self._tracks: dict[int, _TrackState] = {}

    def update(self, detections: list[Detection]) -> list[tuple[int, Detection]]:
        """Associate current-frame detections with active tracks and return (track_id, detection)."""
        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        unmatched_track_ids = set(self._tracks.keys())
        outputs: list[tuple[int, Detection]] = []

        # Stage 1: match high-confidence detections
        matched_high_idx, unmatched_track_ids = self._associate(high_dets, unmatched_track_ids, outputs)

        # Stage 2 (ByteTrack recovery): match remaining tracks against low-confidence detections
        _, unmatched_track_ids = self._associate(low_dets, unmatched_track_ids, outputs)

        # Age unmatched tracks
        for tid in list(unmatched_track_ids):
            self._tracks[tid].missed_frames += 1
            if self._tracks[tid].missed_frames > self.max_missed_frames:
                del self._tracks[tid]

        # Spawn new tracks for unmatched high-confidence detections
        for idx, det in enumerate(high_dets):
            if idx in matched_high_idx:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = _TrackState(
                track_id=tid,
                bbox_xyxy=det.bbox_xyxy,
                confidence=det.confidence,
                jersey_rgb=det.jersey_rgb,
                missed_frames=0,
            )
            outputs.append((tid, det))

        outputs.sort(key=lambda item: item[0])
        return outputs

    def _associate(
        self,
        dets: list[Detection],
        candidate_track_ids: set[int],
        outputs: list[tuple[int, Detection]],
    ) -> tuple[set[int], set[int]]:
        matched_det_indices: set[int] = set()
        remaining_tracks = set(candidate_track_ids)
        if not dets or not remaining_tracks:
            return matched_det_indices, remaining_tracks

        pairs: list[tuple[float, int, int]] = []
        for det_idx, det in enumerate(dets):
            for tid in remaining_tracks:
                iou = compute_iou(det.bbox_xyxy, self._tracks[tid].bbox_xyxy)
                if iou >= self.iou_thresh:
                    pairs.append((iou, tid, det_idx))

        pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
        for _iou, tid, det_idx in pairs:
            if tid not in remaining_tracks or det_idx in matched_det_indices:
                continue
            det = dets[det_idx]
            track = self._tracks[tid]
            track.bbox_xyxy = det.bbox_xyxy
            track.confidence = det.confidence
            if det.jersey_rgb is not None:
                track.jersey_rgb = det.jersey_rgb
            track.missed_frames = 0
            remaining_tracks.remove(tid)
            matched_det_indices.add(det_idx)
            outputs.append((tid, det))

        return matched_det_indices, remaining_tracks


def cluster_jerseys_kmeans(
    rgb_samples: list[tuple[float, float, float]],
    *,
    max_iter: int = 20,
) -> list[str]:
    """Deterministically cluster player jersey RGB colors into 'team_a' and 'team_b'."""
    if not rgb_samples:
        return []
    if len(rgb_samples) == 1:
        return ["team_a"]

    data = np.asarray(rgb_samples, dtype=np.float64)
    # Deterministic initialization: pick the two most distant RGB vectors
    diffs = data[:, None, :] - data[None, :, :]
    dist_sq = np.sum(diffs**2, axis=2)
    i0, i1 = np.unravel_index(int(np.argmax(dist_sq)), dist_sq.shape)
    c0 = data[i0].copy()
    c1 = data[i1].copy()

    labels = np.zeros(len(data), dtype=np.int64)
    for _ in range(max_iter):
        d0 = np.sum((data - c0) ** 2, axis=1)
        d1 = np.sum((data - c1) ** 2, axis=1)
        new_labels = (d1 < d0).astype(np.int64)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        if np.any(labels == 0):
            c0 = np.mean(data[labels == 0], axis=0)
        if np.any(labels == 1):
            c1 = np.mean(data[labels == 1], axis=0)

    # Canonical ordering by luminance so cluster labels stay deterministic
    lum0 = float(0.299 * c0[0] + 0.587 * c0[1] + 0.114 * c0[2])
    lum1 = float(0.299 * c1[0] + 0.587 * c1[1] + 0.114 * c1[2])
    if lum0 <= lum1:
        return ["team_a" if lbl == 0 else "team_b" for lbl in labels]
    return ["team_b" if lbl == 0 else "team_a" for lbl in labels]
