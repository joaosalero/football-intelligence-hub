from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from ...registry_helpers import load_json_file
    from ...utils import write_json
    from ..services import DATASET_ROOT, log_event
    from .cache.sequence_cache import load_cached_temporal, sequence_cache_key, temporal_output_path
    from .contracts.temporal_contracts import temporal_manifest, temporal_record
except ImportError:
    from registry_helpers import load_json_file
    from utils import write_json
    from vision.services import DATASET_ROOT, log_event
    from vision.temporal.cache.sequence_cache import load_cached_temporal, sequence_cache_key, temporal_output_path
    from vision.temporal.contracts.temporal_contracts import temporal_manifest, temporal_record


def temporal_dir_for(dataset_id: str, ingestion_id: str) -> Path:
    return DATASET_ROOT / dataset_id / "vision" / "temporal" / ingestion_id


def _semantic_manifest_path(dataset_id: str, ingestion_id: str) -> Path:
    return DATASET_ROOT / dataset_id / "vision" / "semantic" / ingestion_id / "semantic_manifest.json"


def _semantic_items(semantic_manifest: dict[str, Any]) -> list[dict[str, Any]]:
    items = []
    for ref in semantic_manifest.get("semantic_refs", []):
        item = load_json_file(ref, warn=False)
        if item:
            items.append(item)
    return sorted(items, key=lambda item: (item.get("timestamp") is None, item.get("timestamp", 0), item.get("frame_index", 0)))


def _delta(current: float, other: float) -> float:
    return round(abs(float(current) - float(other)), 6)


def _histogram_delta(current: list[Any], other: list[Any]) -> float:
    if not current or not other or len(current) != len(other):
        return 0.0
    return round(sum(abs(float(left) - float(right)) for left, right in zip(current, other)) / 2.0, 6)


def _continuity_score(brightness_delta: float, histogram_delta: float, edge_density_delta: float, motion_delta_score: float) -> float:
    weighted = (brightness_delta * 0.25) + (histogram_delta * 0.35) + (edge_density_delta * 0.2) + (min(motion_delta_score, 1.0) * 0.2)
    return round(max(0.0, min(1.0, 1.0 - weighted)), 6)


def build_temporal_context(previous_item: dict[str, Any] | None, current_item: dict[str, Any], next_item: dict[str, Any] | None) -> dict[str, Any]:
    previous_descriptors = (previous_item or {}).get("descriptors", {})
    current_descriptors = current_item.get("descriptors", {})
    next_descriptors = (next_item or {}).get("descriptors", {})
    previous_timestamp = (previous_item or {}).get("timestamp")
    current_timestamp = current_item.get("timestamp")
    next_timestamp = (next_item or {}).get("timestamp")
    temporal_distance_ms = 0
    if previous_timestamp is not None and current_timestamp is not None:
        temporal_distance_ms = int(round((float(current_timestamp) - float(previous_timestamp)) * 1000))
    brightness_delta = _delta(current_descriptors.get("brightness", 0.0), previous_descriptors.get("brightness", current_descriptors.get("brightness", 0.0)))
    histogram_delta = _histogram_delta(current_descriptors.get("histogram_summary", []), previous_descriptors.get("histogram_summary", []))
    edge_density_delta = _delta(current_descriptors.get("edge_density", 0.0), previous_descriptors.get("edge_density", current_descriptors.get("edge_density", 0.0)))
    motion_delta_score = float(current_descriptors.get("motion_delta_vs_previous", 0.0) or 0.0)
    return {
        "previous_frame_id": (previous_item or {}).get("frame_id", ""),
        "next_frame_id": (next_item or {}).get("frame_id", ""),
        "temporal_distance_ms": temporal_distance_ms,
        "next_temporal_distance_ms": int(round((float(next_timestamp) - float(current_timestamp)) * 1000)) if next_timestamp is not None and current_timestamp is not None else 0,
        "motion_delta_score": round(motion_delta_score, 6),
        "brightness_delta": brightness_delta,
        "histogram_delta": histogram_delta,
        "edge_density_delta": edge_density_delta,
        "next_brightness_delta": _delta(current_descriptors.get("brightness", 0.0), next_descriptors.get("brightness", current_descriptors.get("brightness", 0.0))) if next_item else 0.0,
        "continuity_score": _continuity_score(brightness_delta, histogram_delta, edge_density_delta, motion_delta_score),
    }


def generate_temporal_context(
    *,
    dataset_id: str,
    ingestion_id: str,
    semantic_manifest_ref: str = "",
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    semantic_manifest_path = Path(semantic_manifest_ref) if semantic_manifest_ref else _semantic_manifest_path(dataset_id, ingestion_id)
    semantic_manifest = load_json_file(semantic_manifest_path, warn=False)
    semantic_items = _semantic_items(semantic_manifest) if isinstance(semantic_manifest, dict) else []
    temporal_dir = temporal_dir_for(dataset_id, ingestion_id)
    log_path = DATASET_ROOT / dataset_id / "vision" / "logs" / f"{ingestion_id}_temporal_context.jsonl"
    if dry_run:
        return {
            "schema_version": "football_vision_temporal_context_plan_v1",
            "dataset_id": dataset_id,
            "ingestion_id": ingestion_id,
            "semantic_manifest_ref": str(semantic_manifest_path.resolve()),
            "temporal_dir": str(temporal_dir.resolve()),
            "semantic_count": len(semantic_items),
            "status": "dry_run",
        }
    temporal_dir.mkdir(parents=True, exist_ok=True)
    log_event(log_path, "temporal_frame_context_started", dataset_id=dataset_id, ingestion_id=ingestion_id, semantic_count=len(semantic_items))
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    cache_hits = 0
    for index, semantic_item in enumerate(semantic_items):
        previous_item = semantic_items[index - 1] if index > 0 else None
        next_item = semantic_items[index + 1] if index + 1 < len(semantic_items) else None
        cache_key = sequence_cache_key(previous_item, semantic_item, next_item)
        output_path = temporal_output_path(temporal_dir, semantic_item)
        cached = None if force else load_cached_temporal(output_path, cache_key)
        if cached:
            cached["cache"]["cache_hit"] = True
            write_json(output_path, cached)
            records.append(cached)
            cache_hits += 1
            continue
        try:
            context = build_temporal_context(previous_item, semantic_item, next_item)
            record = temporal_record(
                dataset_id=dataset_id,
                ingestion_id=ingestion_id,
                semantic_item=semantic_item,
                previous_item=previous_item,
                next_item=next_item,
                temporal_ref=output_path,
                temporal_context=context,
                cache_key=cache_key,
                cache_hit=False,
            )
            write_json(output_path, record)
            records.append(record)
        except Exception as exc:
            errors.append({"frame_id": semantic_item.get("frame_id", ""), "error": str(exc)})
    manifest = temporal_manifest(
        dataset_id=dataset_id,
        ingestion_id=ingestion_id,
        semantic_manifest_ref=str(semantic_manifest_path.resolve()),
        temporal_dir=temporal_dir,
        temporal_records=records,
        cache_hits=cache_hits,
        errors=errors,
    )
    write_json(temporal_dir / "temporal_manifest.json", manifest)
    log_event(log_path, "temporal_frame_context_completed", temporal_count=len(records), cache_hits=cache_hits, error_count=len(errors))
    return manifest


def discover_semantic_manifests(dataset_id: str = "") -> list[dict[str, str]]:
    roots = [DATASET_ROOT / dataset_id / "vision"] if dataset_id else sorted(DATASET_ROOT.glob("*/vision"))
    items = []
    for root in roots:
        current_dataset = root.parent.name
        for manifest_path in sorted((root / "semantic").glob("*/semantic_manifest.json")):
            payload = load_json_file(manifest_path, warn=False)
            ingestion_id = payload.get("ingestion_id", manifest_path.parent.name)
            items.append({"dataset_id": current_dataset, "ingestion_id": ingestion_id, "semantic_manifest_ref": str(manifest_path.resolve())})
    return items


def generate_batch(dataset_id: str = "", ingestion_id: str = "", *, force: bool = False, dry_run: bool = False) -> list[dict[str, Any]]:
    items = discover_semantic_manifests(dataset_id)
    if ingestion_id:
        items = [item for item in items if item.get("ingestion_id") == ingestion_id]
    return [generate_temporal_context(dataset_id=item["dataset_id"], ingestion_id=item["ingestion_id"], semantic_manifest_ref=item["semantic_manifest_ref"], force=force, dry_run=dry_run) for item in items]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate lightweight temporal frame context metadata.")
    parser.add_argument("command", choices=["generate", "summary"])
    parser.add_argument("--dataset-id", default="")
    parser.add_argument("--ingestion-id", default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    payload = generate_batch(args.dataset_id, args.ingestion_id, force=args.force, dry_run=args.dry_run)
    if args.command == "summary":
        payload = [{"dataset_id": item.get("dataset_id"), "ingestion_id": item.get("ingestion_id"), "temporal_count": item.get("temporal_count", item.get("semantic_count", 0)), "cache_hit_count": item.get("cache_hit_count", 0), "error_count": item.get("error_count", 0), "status": item.get("status", "completed")} for item in payload]
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"temporal_runs={len(payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

