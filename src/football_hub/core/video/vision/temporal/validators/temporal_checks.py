from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from ....registry_helpers import load_json_file
    from ...services import DATASET_ROOT
    from ..cache.sequence_cache import sequence_cache_key
except ImportError:
    from registry_helpers import load_json_file
    from vision.services import DATASET_ROOT
    from vision.temporal.cache.sequence_cache import sequence_cache_key


def _semantic_items(semantic_manifest: dict[str, Any]) -> list[dict[str, Any]]:
    items = []
    for ref in semantic_manifest.get("semantic_refs", []):
        payload = load_json_file(ref, warn=False)
        if payload:
            items.append(payload)
    return sorted(items, key=lambda item: (item.get("timestamp") is None, item.get("timestamp", 0), item.get("frame_index", 0)))


def validate_temporal_contexts(dataset_id: str = "") -> dict[str, list[dict[str, Any]]]:
    roots = [DATASET_ROOT / dataset_id / "vision"] if dataset_id else sorted(DATASET_ROOT.glob("*/vision"))
    missing_temporal_metadata = []
    broken_frame_sequences = []
    invalid_continuity_values = []
    temporal_cache_mismatches = []
    timestamp_ordering_issues = []

    for root in roots:
        if not root.exists():
            continue
        for semantic_manifest_path in sorted((root / "semantic").glob("*/semantic_manifest.json")):
            semantic_manifest = load_json_file(semantic_manifest_path, warn=False)
            ingestion_id = semantic_manifest.get("ingestion_id", semantic_manifest_path.parent.name)
            semantic_items = _semantic_items(semantic_manifest)
            temporal_manifest_path = root / "temporal" / ingestion_id / "temporal_manifest.json"
            temporal_manifest = load_json_file(temporal_manifest_path, warn=False)
            if semantic_items and not temporal_manifest:
                missing_temporal_metadata.append({"semantic_manifest_ref": str(semantic_manifest_path), "temporal_manifest_ref": str(temporal_manifest_path)})
                continue
            temporal_refs = temporal_manifest.get("temporal_refs", []) if isinstance(temporal_manifest, dict) else []
            temporal_by_frame = {}
            for ref in temporal_refs:
                payload = load_json_file(ref, warn=False)
                if payload:
                    temporal_by_frame[payload.get("frame_id", "")] = payload
            for index, semantic_item in enumerate(semantic_items):
                previous_item = semantic_items[index - 1] if index > 0 else None
                next_item = semantic_items[index + 1] if index + 1 < len(semantic_items) else None
                temporal = temporal_by_frame.get(semantic_item.get("frame_id", ""))
                if not temporal:
                    missing_temporal_metadata.append({"frame_id": semantic_item.get("frame_id", ""), "temporal_manifest_ref": str(temporal_manifest_path)})
                    continue
                if temporal.get("previous_frame_id", "") != (previous_item or {}).get("frame_id", "") or temporal.get("next_frame_id", "") != (next_item or {}).get("frame_id", ""):
                    broken_frame_sequences.append({"temporal_ref": temporal.get("temporal_ref", ""), "frame_id": semantic_item.get("frame_id", "")})
                score = temporal.get("temporal_context", {}).get("continuity_score")
                if score is None or float(score) < 0.0 or float(score) > 1.0:
                    invalid_continuity_values.append({"temporal_ref": temporal.get("temporal_ref", ""), "continuity_score": score})
                expected_key = sequence_cache_key(previous_item, semantic_item, next_item)
                actual_key = temporal.get("cache", {}).get("sequence_cache_key", "")
                if actual_key != expected_key:
                    temporal_cache_mismatches.append({"temporal_ref": temporal.get("temporal_ref", ""), "error": "sequence_cache_key_mismatch"})
                previous_timestamp = (previous_item or {}).get("timestamp")
                current_timestamp = semantic_item.get("timestamp")
                if previous_timestamp is not None and current_timestamp is not None and float(current_timestamp) < float(previous_timestamp):
                    timestamp_ordering_issues.append({"frame_id": semantic_item.get("frame_id", ""), "previous_timestamp": previous_timestamp, "timestamp": current_timestamp})
    return {
        "missing_temporal_metadata": missing_temporal_metadata,
        "broken_frame_sequences": broken_frame_sequences,
        "invalid_temporal_continuity_values": invalid_continuity_values,
        "temporal_cache_mismatches": temporal_cache_mismatches,
        "temporal_timestamp_ordering_issues": timestamp_ordering_issues,
    }

