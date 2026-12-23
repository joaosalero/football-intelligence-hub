from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from ....utils import utc_now
except ImportError:
    from utils import utc_now


MOVEMENT_SEGMENT_SCHEMA_VERSION = "football_vision_movement_segment_v1"
MOVEMENT_MANIFEST_SCHEMA_VERSION = "football_vision_movement_manifest_v1"


def movement_segment(
    *,
    dataset_id: str,
    ingestion_id: str,
    segment_index: int,
    segment_items: list[dict[str, Any]],
    segment_digest: str,
) -> dict[str, Any]:
    start = segment_items[0]
    end = segment_items[-1]
    motion_scores = [float(item.get("temporal_context", {}).get("motion_delta_score", 0.0) or 0.0) for item in segment_items]
    continuity_scores = [float(item.get("temporal_context", {}).get("continuity_score", 0.0) or 0.0) for item in segment_items]
    start_timestamp = float(start.get("timestamp") or 0.0)
    end_timestamp = float(end.get("timestamp") or start_timestamp)
    return {
        "schema_version": MOVEMENT_SEGMENT_SCHEMA_VERSION,
        "segment_id": f"{ingestion_id}:movement:{segment_index:06d}",
        "dataset_id": dataset_id,
        "ingestion_id": ingestion_id,
        "segment_index": segment_index,
        "start_frame_id": start.get("frame_id", ""),
        "end_frame_id": end.get("frame_id", ""),
        "start_timestamp": start_timestamp,
        "end_timestamp": end_timestamp,
        "duration_ms": int(round(max(0.0, end_timestamp - start_timestamp) * 1000)),
        "average_motion_score": round(sum(motion_scores) / max(len(motion_scores), 1), 6),
        "continuity_average": round(sum(continuity_scores) / max(len(continuity_scores), 1), 6),
        "frame_count": len(segment_items),
        "segment_hash": segment_digest,
        "frame_refs": [item.get("frame_id", "") for item in segment_items],
        "temporal_refs": [item.get("temporal_ref", "") for item in segment_items],
        "lineage_refs": {
            "ingestion_id": ingestion_id,
            "temporal_refs": [item.get("temporal_ref", "") for item in segment_items],
            "execution_type": "movement_grouping",
        },
        "created_at": utc_now(),
    }


def movement_manifest(
    *,
    dataset_id: str,
    ingestion_id: str,
    temporal_manifest_ref: str,
    movement_dir: Path,
    segments: list[dict[str, Any]],
    cache_key: str,
    cache_hit: bool,
    continuity_threshold: float,
    motion_split_threshold: float,
    errors: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": MOVEMENT_MANIFEST_SCHEMA_VERSION,
        "created_at": utc_now(),
        "dataset_id": dataset_id,
        "ingestion_id": ingestion_id,
        "execution_type": "movement_grouping",
        "temporal_manifest_ref": temporal_manifest_ref,
        "movement_dir": str(movement_dir.resolve()),
        "segment_count": len(segments),
        "segments": segments,
        "cache": {
            "cache_hit": cache_hit,
            "movement_cache_key": cache_key,
        },
        "parameters": {
            "continuity_threshold": continuity_threshold,
            "motion_split_threshold": motion_split_threshold,
        },
        "error_count": len(errors),
        "errors": errors,
        "lineage_refs": {
            "ingestion_id": ingestion_id,
            "temporal_manifest_ref": temporal_manifest_ref,
            "execution_type": "movement_grouping",
        },
    }

