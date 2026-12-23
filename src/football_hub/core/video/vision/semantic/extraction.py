from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from ...registry_helpers import load_json_file
    from ...utils import write_json
    from ..cache.frame_cache import load_cached_semantic, semantic_output_path
    from ..contracts.semantic_contracts import semantic_manifest, semantic_record
    from ..descriptors.lightweight import describe_frame
    from ..services import DATASET_ROOT, log_event
except ImportError:
    from registry_helpers import load_json_file
    from utils import write_json
    from vision.cache.frame_cache import load_cached_semantic, semantic_output_path
    from vision.contracts.semantic_contracts import semantic_manifest, semantic_record
    from vision.descriptors.lightweight import describe_frame
    from vision.services import DATASET_ROOT, log_event


def semantic_dir_for(dataset_id: str, ingestion_id: str) -> Path:
    return DATASET_ROOT / dataset_id / "vision" / "semantic" / ingestion_id


def _manifest_path(dataset_id: str, ingestion_id: str) -> Path:
    return DATASET_ROOT / dataset_id / "vision" / "metadata" / ingestion_id / "frames_manifest.json"


def extract_frame_semantics(
    *,
    dataset_id: str,
    ingestion_id: str,
    frame_manifest_ref: str = "",
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    frame_manifest_path = Path(frame_manifest_ref) if frame_manifest_ref else _manifest_path(dataset_id, ingestion_id)
    frame_manifest = load_json_file(frame_manifest_path, warn=False)
    semantic_dir = semantic_dir_for(dataset_id, ingestion_id)
    log_path = DATASET_ROOT / dataset_id / "vision" / "logs" / f"{ingestion_id}_frame_semantics.jsonl"
    frames = frame_manifest.get("frames", []) if isinstance(frame_manifest, dict) else []
    if dry_run:
        return {
            "schema_version": "football_vision_semantic_extraction_plan_v1",
            "dataset_id": dataset_id,
            "ingestion_id": ingestion_id,
            "frame_manifest_ref": str(frame_manifest_path.resolve()),
            "semantic_dir": str(semantic_dir.resolve()),
            "frame_count": len(frames),
            "status": "dry_run",
        }
    semantic_dir.mkdir(parents=True, exist_ok=True)
    log_event(log_path, "frame_semantic_extraction_started", dataset_id=dataset_id, ingestion_id=ingestion_id, frame_count=len(frames))
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    cache_hits = 0
    previous_frame_path: Path | None = None
    for frame in frames:
        frame_path = Path(frame.get("frame_path", ""))
        frame_checksum = frame.get("checksum", "")
        output_path = semantic_output_path(semantic_dir, frame)
        if not frame_path.is_file():
            errors.append({"frame_id": frame.get("frame_id", ""), "frame_path": str(frame_path), "error": "missing_frame"})
            continue
        cached = None if force else load_cached_semantic(output_path, frame_checksum)
        if cached:
            cached["cache"]["cache_hit"] = True
            write_json(output_path, cached)
            records.append(cached)
            cache_hits += 1
            previous_frame_path = frame_path
            continue
        try:
            descriptors = describe_frame(frame_path, previous_frame_path)
            record = semantic_record(
                dataset_id=dataset_id,
                ingestion_id=ingestion_id,
                frame=frame,
                semantic_ref=output_path,
                descriptors=descriptors,
                cache_hit=False,
            )
            write_json(output_path, record)
            records.append(record)
        except Exception as exc:
            errors.append({"frame_id": frame.get("frame_id", ""), "frame_path": str(frame_path), "error": str(exc)})
        previous_frame_path = frame_path
    manifest = semantic_manifest(
        dataset_id=dataset_id,
        ingestion_id=ingestion_id,
        frame_manifest_ref=str(frame_manifest_path.resolve()),
        semantic_dir=semantic_dir,
        semantic_records=records,
        cache_hits=cache_hits,
        processed=len(records),
        errors=errors,
    )
    write_json(semantic_dir / "semantic_manifest.json", manifest)
    log_event(log_path, "frame_semantic_extraction_completed", semantic_count=len(records), cache_hits=cache_hits, error_count=len(errors))
    return manifest


def discover_ingestions(dataset_id: str = "") -> list[dict[str, str]]:
    roots = [DATASET_ROOT / dataset_id / "vision"] if dataset_id else sorted(DATASET_ROOT.glob("*/vision"))
    items = []
    for root in roots:
        current_dataset = root.parent.name
        for manifest_path in sorted((root / "metadata").glob("*/frames_manifest.json")):
            payload = load_json_file(manifest_path, warn=False)
            ingestion_id = payload.get("ingestion_id", manifest_path.parent.name)
            items.append({"dataset_id": current_dataset, "ingestion_id": ingestion_id, "frame_manifest_ref": str(manifest_path.resolve())})
    return items


def generate_batch(dataset_id: str = "", ingestion_id: str = "", *, force: bool = False, dry_run: bool = False) -> list[dict[str, Any]]:
    ingestions = discover_ingestions(dataset_id)
    if ingestion_id:
        ingestions = [item for item in ingestions if item.get("ingestion_id") == ingestion_id]
    return [extract_frame_semantics(dataset_id=item["dataset_id"], ingestion_id=item["ingestion_id"], frame_manifest_ref=item["frame_manifest_ref"], force=force, dry_run=dry_run) for item in ingestions]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate lightweight frame-level semantic descriptors.")
    parser.add_argument("command", choices=["generate", "summary"])
    parser.add_argument("--dataset-id", default="")
    parser.add_argument("--ingestion-id", default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    payload = generate_batch(args.dataset_id, args.ingestion_id, force=args.force, dry_run=args.dry_run)
    if args.command == "summary":
        payload = [{"dataset_id": item.get("dataset_id"), "ingestion_id": item.get("ingestion_id"), "semantic_count": item.get("semantic_count", item.get("frame_count", 0)), "cache_hit_count": item.get("cache_hit_count", 0), "error_count": item.get("error_count", 0), "status": item.get("status", "completed")} for item in payload]
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"semantic_runs={len(payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
