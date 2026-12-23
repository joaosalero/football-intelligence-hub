from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from ....utils import utc_now
except ImportError:
    from utils import utc_now


TEMPORAL_RECORD_SCHEMA_VERSION = "football_vision_temporal_context_v1"
TEMPORAL_MANIFEST_SCHEMA_VERSION = "football_vision_temporal_manifest_v1"


def temporal_record(
    *,
    dataset_id: str,
    ingestion_id: str,
    semantic_item: dict[str, Any],
    previous_item: dict[str, Any] | None,
    next_item: dict[str, Any] | None,
    temporal_ref: Path,
    temporal_context: dict[str, Any],
    cache_key: str,
    cache_hit: bool,
) -> dict[str, Any]:
    frame_id = semantic_item.get("frame_id", "")
    return {
        "schema_version": TEMPORAL_RECORD_SCHEMA_VERSION,
        "temporal_id": f"{frame_id}:temporal",
        "dataset_id": dataset_id,
        "ingestion_id": ingestion_id,
        "frame_id": frame_id,
        "frame_index": semantic_item.get("frame_index"),
        "timestamp": semantic_item.get("timestamp"),
        "previous_frame_id": (previous_item or {}).get("frame_id", ""),
        "next_frame_id": (next_item or {}).get("frame_id", ""),
        "semantic_ref": semantic_item.get("semantic_ref", ""),
        "temporal_ref": str(temporal_ref.resolve()),
        "temporal_context": temporal_context,
        "cache": {
            "cache_hit": cache_hit,
            "sequence_cache_key": cache_key,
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
            "semantic_ref": semantic_item.get("semantic_ref", ""),
            "previous_semantic_ref": (previous_item or {}).get("semantic_ref", ""),
            "next_semantic_ref": (next_item or {}).get("semantic_ref", ""),
            "execution_type": "temporal_frame_context",
        },
        "created_at": utc_now(),
    }


def temporal_manifest(
    *,
    dataset_id: str,
    ingestion_id: str,
    semantic_manifest_ref: str,
    temporal_dir: Path,
    temporal_records: list[dict[str, Any]],
    cache_hits: int,
    errors: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": TEMPORAL_MANIFEST_SCHEMA_VERSION,
        "created_at": utc_now(),
        "dataset_id": dataset_id,
        "ingestion_id": ingestion_id,
        "execution_type": "temporal_frame_context",
        "semantic_manifest_ref": semantic_manifest_ref,
        "temporal_dir": str(temporal_dir.resolve()),
        "temporal_count": len(temporal_records),
        "cache_hit_count": cache_hits,
        "error_count": len(errors),
        "errors": errors,
        "temporal_refs": [record.get("temporal_ref", "") for record in temporal_records],
        "lineage_refs": {
            "ingestion_id": ingestion_id,
            "semantic_manifest_ref": semantic_manifest_ref,
            "execution_type": "temporal_frame_context",
        },
    }

