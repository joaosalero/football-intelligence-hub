from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from ...utils import utc_now
except ImportError:
    from utils import utc_now


SCHEMA_VERSION = "football_vision_frame_semantics_v1"
MANIFEST_SCHEMA_VERSION = "football_vision_semantic_manifest_v1"


def semantic_record(
    *,
    dataset_id: str,
    ingestion_id: str,
    frame: dict[str, Any],
    semantic_ref: Path,
    descriptors: dict[str, Any],
    cache_hit: bool,
) -> dict[str, Any]:
    frame_id = frame.get("frame_id", "")
    return {
        "schema_version": SCHEMA_VERSION,
        "semantic_id": f"{frame_id}:semantic",
        "dataset_id": dataset_id,
        "ingestion_id": ingestion_id,
        "frame_id": frame_id,
        "frame_index": frame.get("frame_index"),
        "timestamp": frame.get("timestamp"),
        "source_video": frame.get("source_video", ""),
        "frame_path": frame.get("frame_path", ""),
        "frame_checksum": frame.get("checksum", ""),
        "semantic_ref": str(semantic_ref.resolve()),
        "descriptors": descriptors,
        "cache": {
            "cache_hit": cache_hit,
            "cache_key": frame.get("checksum", ""),
        },
        "security": {
            "local_only": True,
            "external_uploads": False,
            "telemetry": False,
            "cloud_apis": False,
        },
        "lineage_refs": {
            "ingestion_id": ingestion_id,
            "frame_id": frame_id,
            "frame_path": frame.get("frame_path", ""),
            "source_video": frame.get("source_video", ""),
            "execution_type": "frame_semantic_extraction",
        },
        "created_at": utc_now(),
    }


def semantic_manifest(
    *,
    dataset_id: str,
    ingestion_id: str,
    frame_manifest_ref: str,
    semantic_dir: Path,
    semantic_records: list[dict[str, Any]],
    cache_hits: int,
    processed: int,
    errors: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at": utc_now(),
        "dataset_id": dataset_id,
        "ingestion_id": ingestion_id,
        "execution_type": "frame_semantic_extraction",
        "frame_manifest_ref": frame_manifest_ref,
        "semantic_dir": str(semantic_dir.resolve()),
        "semantic_count": len(semantic_records),
        "processed_count": processed,
        "cache_hit_count": cache_hits,
        "error_count": len(errors),
        "errors": errors,
        "semantic_refs": [record.get("semantic_ref", "") for record in semantic_records],
        "lineage_refs": {
            "ingestion_id": ingestion_id,
            "frame_manifest_ref": frame_manifest_ref,
            "execution_type": "frame_semantic_extraction",
        },
    }
