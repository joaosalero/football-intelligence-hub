from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from ...registry_helpers import load_json_file
    from ...utils import write_json
    from ..services import DATASET_ROOT, log_event
    from .cache.segment_cache import load_cached_manifest, movement_run_cache_key, segment_hash
    from .contracts.movement_contracts import movement_manifest, movement_segment
except ImportError:
    from registry_helpers import load_json_file
    from utils import write_json
    from vision.services import DATASET_ROOT, log_event
    from vision.movement.cache.segment_cache import load_cached_manifest, movement_run_cache_key, segment_hash
    from vision.movement.contracts.movement_contracts import movement_manifest, movement_segment


def movement_dir_for(dataset_id: str, ingestion_id: str) -> Path:
    return DATASET_ROOT / dataset_id / "vision" / "movement" / ingestion_id


def _temporal_manifest_path(dataset_id: str, ingestion_id: str) -> Path:
    return DATASET_ROOT / dataset_id / "vision" / "temporal" / ingestion_id / "temporal_manifest.json"


def _temporal_items(temporal_manifest: dict[str, Any]) -> list[dict[str, Any]]:
    items = []
    for ref in temporal_manifest.get("temporal_refs", []):
        item = load_json_file(ref, warn=False)
        if item:
            items.append(item)
    return sorted(items, key=lambda item: (item.get("timestamp") is None, item.get("timestamp", 0), item.get("frame_index", 0)))


def _starts_new_segment(item: dict[str, Any], continuity_threshold: float, motion_split_threshold: float) -> bool:
    context = item.get("temporal_context", {})
    continuity = float(context.get("continuity_score", 1.0) or 0.0)
    motion = float(context.get("motion_delta_score", 0.0) or 0.0)
    histogram = float(context.get("histogram_delta", 0.0) or 0.0)
    brightness = float(context.get("brightness_delta", 0.0) or 0.0)
    edge = float(context.get("edge_density_delta", 0.0) or 0.0)
    visual_delta = (histogram * 0.45) + (brightness * 0.25) + (edge * 0.3)
    return continuity < continuity_threshold or motion > motion_split_threshold or visual_delta > (1.0 - continuity_threshold)


def group_temporal_items(
    temporal_items: list[dict[str, Any]],
    *,
    dataset_id: str,
    ingestion_id: str,
    continuity_threshold: float,
    motion_split_threshold: float,
) -> list[dict[str, Any]]:
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for item in temporal_items:
        if current and _starts_new_segment(item, continuity_threshold, motion_split_threshold):
            groups.append(current)
            current = []
        current.append(item)
    if current:
        groups.append(current)
    return [
        movement_segment(
            dataset_id=dataset_id,
            ingestion_id=ingestion_id,
            segment_index=index,
            segment_items=items,
            segment_digest=segment_hash(items),
        )
        for index, items in enumerate(groups, start=1)
    ]


def generate_movement_segments(
    *,
    dataset_id: str,
    ingestion_id: str,
    temporal_manifest_ref: str = "",
    continuity_threshold: float = 0.65,
    motion_split_threshold: float = 0.35,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    temporal_manifest_path = Path(temporal_manifest_ref) if temporal_manifest_ref else _temporal_manifest_path(dataset_id, ingestion_id)
    temporal_manifest_payload = load_json_file(temporal_manifest_path, warn=False)
    temporal_items = _temporal_items(temporal_manifest_payload) if isinstance(temporal_manifest_payload, dict) else []
    movement_dir = movement_dir_for(dataset_id, ingestion_id)
    manifest_path = movement_dir / "movement_manifest.json"
    cache_key = movement_run_cache_key(temporal_items, continuity_threshold, motion_split_threshold)
    log_path = DATASET_ROOT / dataset_id / "vision" / "logs" / f"{ingestion_id}_movement_grouping.jsonl"
    if dry_run:
        return {
            "schema_version": "football_vision_movement_grouping_plan_v1",
            "dataset_id": dataset_id,
            "ingestion_id": ingestion_id,
            "temporal_manifest_ref": str(temporal_manifest_path.resolve()),
            "movement_dir": str(movement_dir.resolve()),
            "temporal_count": len(temporal_items),
            "status": "dry_run",
        }
    movement_dir.mkdir(parents=True, exist_ok=True)
    cached = None if force else load_cached_manifest(manifest_path, cache_key)
    if cached:
        cached["cache"]["cache_hit"] = True
        write_json(manifest_path, cached)
        log_event(log_path, "movement_grouping_cache_hit", dataset_id=dataset_id, ingestion_id=ingestion_id, segment_count=cached.get("segment_count", 0))
        return cached
    log_event(log_path, "movement_grouping_started", dataset_id=dataset_id, ingestion_id=ingestion_id, temporal_count=len(temporal_items))
    errors: list[dict[str, Any]] = []
    segments = group_temporal_items(
        temporal_items,
        dataset_id=dataset_id,
        ingestion_id=ingestion_id,
        continuity_threshold=continuity_threshold,
        motion_split_threshold=motion_split_threshold,
    )
    if temporal_items and not segments:
        errors.append({"error": "empty_movement_segments"})
    manifest = movement_manifest(
        dataset_id=dataset_id,
        ingestion_id=ingestion_id,
        temporal_manifest_ref=str(temporal_manifest_path.resolve()),
        movement_dir=movement_dir,
        segments=segments,
        cache_key=cache_key,
        cache_hit=False,
        continuity_threshold=continuity_threshold,
        motion_split_threshold=motion_split_threshold,
        errors=errors,
    )
    write_json(manifest_path, manifest)
    log_event(log_path, "movement_grouping_completed", segment_count=len(segments), error_count=len(errors))
    return manifest


def discover_temporal_manifests(dataset_id: str = "") -> list[dict[str, str]]:
    roots = [DATASET_ROOT / dataset_id / "vision"] if dataset_id else sorted(DATASET_ROOT.glob("*/vision"))
    items = []
    for root in roots:
        current_dataset = root.parent.name
        for manifest_path in sorted((root / "temporal").glob("*/temporal_manifest.json")):
            payload = load_json_file(manifest_path, warn=False)
            ingestion_id = payload.get("ingestion_id", manifest_path.parent.name)
            items.append({"dataset_id": current_dataset, "ingestion_id": ingestion_id, "temporal_manifest_ref": str(manifest_path.resolve())})
    return items


def generate_batch(
    dataset_id: str = "",
    ingestion_id: str = "",
    *,
    continuity_threshold: float = 0.65,
    motion_split_threshold: float = 0.35,
    force: bool = False,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    items = discover_temporal_manifests(dataset_id)
    if ingestion_id:
        items = [item for item in items if item.get("ingestion_id") == ingestion_id]
    return [
        generate_movement_segments(
            dataset_id=item["dataset_id"],
            ingestion_id=item["ingestion_id"],
            temporal_manifest_ref=item["temporal_manifest_ref"],
            continuity_threshold=continuity_threshold,
            motion_split_threshold=motion_split_threshold,
            force=force,
            dry_run=dry_run,
        )
        for item in items
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate lightweight movement segments from temporal frame context.")
    parser.add_argument("command", choices=["generate", "summary"])
    parser.add_argument("--dataset-id", default="")
    parser.add_argument("--ingestion-id", default="")
    parser.add_argument("--continuity-threshold", type=float, default=0.65)
    parser.add_argument("--motion-split-threshold", type=float, default=0.35)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    payload = generate_batch(
        args.dataset_id,
        args.ingestion_id,
        continuity_threshold=args.continuity_threshold,
        motion_split_threshold=args.motion_split_threshold,
        force=args.force,
        dry_run=args.dry_run,
    )
    if args.command == "summary":
        payload = [{"dataset_id": item.get("dataset_id"), "ingestion_id": item.get("ingestion_id"), "segment_count": item.get("segment_count", 0), "error_count": item.get("error_count", 0), "status": item.get("status", "completed")} for item in payload]
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"movement_runs={len(payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

