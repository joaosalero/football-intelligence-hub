from __future__ import annotations

from typing import Any

try:
    from ....registry_helpers import load_json_file
    from ...services import DATASET_ROOT
    from ..cache.segment_cache import movement_run_cache_key
except ImportError:
    from registry_helpers import load_json_file
    from vision.services import DATASET_ROOT
    from vision.movement.cache.segment_cache import movement_run_cache_key


def _temporal_items(temporal_manifest: dict[str, Any]) -> list[dict[str, Any]]:
    items = []
    for ref in temporal_manifest.get("temporal_refs", []):
        payload = load_json_file(ref, warn=False)
        if payload:
            items.append(payload)
    return sorted(items, key=lambda item: (item.get("timestamp") is None, item.get("timestamp", 0), item.get("frame_index", 0)))


def validate_movement_segments(dataset_id: str = "") -> dict[str, list[dict[str, Any]]]:
    roots = [DATASET_ROOT / dataset_id / "vision"] if dataset_id else sorted(DATASET_ROOT.glob("*/vision"))
    missing_movement_metadata = []
    overlapping_movement_segments = []
    invalid_movement_timestamps = []
    empty_movement_segments = []
    movement_cache_mismatches = []

    for root in roots:
        if not root.exists():
            continue
        for temporal_manifest_path in sorted((root / "temporal").glob("*/temporal_manifest.json")):
            temporal_manifest = load_json_file(temporal_manifest_path, warn=False)
            ingestion_id = temporal_manifest.get("ingestion_id", temporal_manifest_path.parent.name)
            movement_manifest_path = root / "movement" / ingestion_id / "movement_manifest.json"
            movement_manifest = load_json_file(movement_manifest_path, warn=False)
            temporal_items = _temporal_items(temporal_manifest)
            if temporal_items and not movement_manifest:
                missing_movement_metadata.append({"temporal_manifest_ref": str(temporal_manifest_path), "movement_manifest_ref": str(movement_manifest_path)})
                continue
            segments = movement_manifest.get("segments", []) if isinstance(movement_manifest, dict) else []
            if temporal_items and not segments:
                empty_movement_segments.append({"movement_manifest_ref": str(movement_manifest_path), "error": "no_segments"})
            previous_end = None
            for segment in segments:
                start = float(segment.get("start_timestamp", 0.0) or 0.0)
                end = float(segment.get("end_timestamp", 0.0) or 0.0)
                if end < start:
                    invalid_movement_timestamps.append({"segment_id": segment.get("segment_id", ""), "start_timestamp": start, "end_timestamp": end})
                if previous_end is not None and start < previous_end:
                    overlapping_movement_segments.append({"segment_id": segment.get("segment_id", ""), "previous_end_timestamp": previous_end, "start_timestamp": start})
                previous_end = end
                if int(segment.get("frame_count", 0) or 0) <= 0:
                    empty_movement_segments.append({"segment_id": segment.get("segment_id", ""), "error": "empty_segment"})
            params = movement_manifest.get("parameters", {}) if isinstance(movement_manifest, dict) else {}
            expected_key = movement_run_cache_key(
                temporal_items,
                float(params.get("continuity_threshold", 0.65) or 0.65),
                float(params.get("motion_split_threshold", 0.35) or 0.35),
            )
            actual_key = movement_manifest.get("cache", {}).get("movement_cache_key", "") if isinstance(movement_manifest, dict) else ""
            if movement_manifest and actual_key != expected_key:
                movement_cache_mismatches.append({"movement_manifest_ref": str(movement_manifest_path), "error": "movement_cache_key_mismatch"})
    return {
        "missing_movement_metadata": missing_movement_metadata,
        "overlapping_movement_segments": overlapping_movement_segments,
        "invalid_movement_timestamps": invalid_movement_timestamps,
        "empty_movement_segments": empty_movement_segments,
        "movement_cache_mismatches": movement_cache_mismatches,
    }

