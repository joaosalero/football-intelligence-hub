from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from ..utils import utc_now
except ImportError:
    from utils import utc_now


SCHEMA_VERSION = "football_vision_ingestion_v1"


def ingestion_record(
    *,
    ingestion_id: str,
    dataset_id: str,
    source_video: Path,
    status: str,
    extraction_fps: float,
    frame_count: int = 0,
    error: str = "",
    frame_manifest_ref: str = "",
    log_ref: str = "",
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "ingestion_id": ingestion_id,
        "dataset_id": dataset_id,
        "source_video": str(source_video.resolve()),
        "status": status,
        "extraction_fps": extraction_fps,
        "frame_count": frame_count,
        "frame_manifest_ref": frame_manifest_ref,
        "log_ref": log_ref,
        "error": error,
        "security": {
            "local_only": True,
            "external_uploads": False,
            "telemetry": False,
            "cloud_apis": False,
        },
        "lineage_refs": {
            "source_video": str(source_video.resolve()),
            "dataset_id": dataset_id,
            "execution_type": "vision_ingestion",
        },
        "created_at": utc_now(),
    }


def frame_record(
    *,
    ingestion_id: str,
    frame_index: int,
    timestamp: float,
    source_video: Path,
    frame_path: Path,
    extraction_fps: float,
    checksum: str,
) -> dict[str, Any]:
    frame_id = f"{ingestion_id}:frame:{frame_index:06d}"
    return {
        "schema_version": "football_vision_frame_metadata_v1",
        "frame_id": frame_id,
        "ingestion_id": ingestion_id,
        "frame_index": frame_index,
        "timestamp": timestamp,
        "source_video": str(source_video.resolve()),
        "frame_path": str(frame_path.resolve()),
        "extraction_fps": extraction_fps,
        "checksum": checksum,
    }
