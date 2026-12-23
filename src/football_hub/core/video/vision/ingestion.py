from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

try:
    from ..utils import utc_now, write_json
    from .schemas import ingestion_record
    from .services import dataset_id_for_source, extract_frames, log_event, stable_ingestion_id, validate_source_video, vision_layout, write_frame_metadata
except ImportError:
    from utils import utc_now, write_json
    from schemas import ingestion_record
    from services import dataset_id_for_source, extract_frames, log_event, stable_ingestion_id, validate_source_video, vision_layout, write_frame_metadata


def ingest_video(source: str, *, dataset_id: str = "", fps: float = 1.0, dry_run: bool = False, max_size_bytes: int = 0) -> dict[str, Any]:
    source_video = Path(source).expanduser().resolve()
    resolved_dataset_id = dataset_id_for_source(source_video, dataset_id)
    ingestion_id = stable_ingestion_id(source_video) if source_video.exists() and source_video.is_file() else f"vision_ingestion_missing_{hashlib.sha256(str(source_video).encode('utf-8')).hexdigest()[:12]}"
    layout = vision_layout(resolved_dataset_id, ingestion_id)
    log_path = layout["logs"] / f"{ingestion_id}.jsonl"
    errors = validate_source_video(source_video, max_size_bytes)
    if dry_run:
        return {
            "schema_version": "football_vision_ingestion_plan_v1",
            "created_at": utc_now(),
            "dataset_id": resolved_dataset_id,
            "ingestion_id": ingestion_id,
            "source_video": str(source_video),
            "extraction_fps": fps,
            "status": "dry_run",
            "validation_errors": errors,
            "layout": {key: str(value) for key, value in layout.items()},
        }
    for path in layout.values():
        path.mkdir(parents=True, exist_ok=True)
    log_event(log_path, "vision_ingestion_started", ingestion_id=ingestion_id, source_video=str(source_video), fps=fps)
    if errors:
        payload = ingestion_record(
            ingestion_id=ingestion_id,
            dataset_id=resolved_dataset_id,
            source_video=source_video,
            status="failed",
            extraction_fps=fps,
            error="; ".join(item["error"] for item in errors),
            log_ref=str(log_path.resolve()),
        )
        write_json(layout["metadata"] / "ingestion.json", payload)
        log_event(log_path, "vision_ingestion_failed", errors=errors)
        return payload
    try:
        extractor, frames = extract_frames(source_video, layout["frames"], fps)
        frame_manifest = write_frame_metadata(
            ingestion_id=ingestion_id,
            dataset_id=resolved_dataset_id,
            source_video=source_video,
            frames=frames,
            metadata_dir=layout["metadata"],
            fps=fps,
            extractor=extractor,
        )
        status = "completed" if frames else "failed"
        error = "" if frames else "empty frame extraction"
        payload = ingestion_record(
            ingestion_id=ingestion_id,
            dataset_id=resolved_dataset_id,
            source_video=source_video,
            status=status,
            extraction_fps=fps,
            frame_count=len(frames),
            error=error,
            frame_manifest_ref=str((layout["metadata"] / "frames_manifest.json").resolve()),
            log_ref=str(log_path.resolve()),
        )
        write_json(layout["metadata"] / "ingestion.json", payload)
        log_event(log_path, "vision_ingestion_completed", status=status, frame_count=len(frames), extractor=extractor)
        return {**payload, "frame_manifest": frame_manifest}
    except Exception as exc:
        payload = ingestion_record(
            ingestion_id=ingestion_id,
            dataset_id=resolved_dataset_id,
            source_video=source_video,
            status="failed",
            extraction_fps=fps,
            error=str(exc),
            log_ref=str(log_path.resolve()),
        )
        write_json(layout["metadata"] / "ingestion.json", payload)
        log_event(log_path, "vision_ingestion_failed", error=str(exc))
        return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run minimal local football vision ingestion.")
    parser.add_argument("source")
    parser.add_argument("--dataset-id", default="")
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    payload = ingest_video(args.source, dataset_id=args.dataset_id, fps=args.fps, dry_run=args.dry_run)
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"ingestion_id={payload.get('ingestion_id')}")
        print(f"status={payload.get('status')}")
        print(f"frames={payload.get('frame_count', 0)}")
    return 0 if payload.get("status") in {"completed", "dry_run"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
