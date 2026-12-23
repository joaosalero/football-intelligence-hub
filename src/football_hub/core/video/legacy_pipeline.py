from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    from .extract_frames import FRAME_ROOT, extract_frames, sampling_interval
    from .ingest_video import MANIFEST_DIR, build_manifest, write_manifest
    from .ingest_video import update_manifest_processing
    from .metadata_schema import enrichment_placeholders
    from .segment_video import segment_source
    from .session_manager import start_session, update_session
    from .temporal_index import TIMELINE_DIR, build_timeline, write_timeline
    from .utils import command_available, discover_videos, local_lock, normalize_path, utc_now, write_json
except ImportError:
    from extract_frames import FRAME_ROOT, extract_frames, sampling_interval
    from ingest_video import MANIFEST_DIR, build_manifest, write_manifest
    from ingest_video import update_manifest_processing
    from metadata_schema import enrichment_placeholders
    from segment_video import segment_source
    from session_manager import start_session, update_session
    from temporal_index import TIMELINE_DIR, build_timeline, write_timeline
    from utils import command_available, discover_videos, local_lock, normalize_path, utc_now, write_json


ROOT = Path(__file__).resolve().parent
METADATA_DIR = ROOT / "outputs" / "metadata"
PREVIEW_DIR = ROOT / "outputs" / "previews"


def derived_metadata(manifest: dict[str, Any], timeline: dict[str, Any], segments: dict[str, Any], status: str, error: str = "", session_id: str = "") -> dict[str, Any]:
    frames = timeline.get("frames", [])
    timestamps = [frame.get("timestamp_seconds") for frame in frames]
    placeholders = enrichment_placeholders()
    return {
        "schema_version": manifest.get("schema_version", "football_video_preprocess_v1"),
        "record_type": "football_video_derived_metadata",
        "created_at": utc_now(),
        "source_id": manifest["source_id"],
        "source_file": manifest.get("source_file", ""),
        "source_path": manifest.get("source_path", ""),
        "lineage": {
            "derived_from": manifest.get("source_path", ""),
            "parent_source": manifest.get("source_id", ""),
            "processing_session": session_id,
            "export_origin": "",
            "snapshot_origin": "",
        },
        "packaging_readiness": {
            "train_ready": bool(segments.get("segments")),
            "embedding_ready": status == "available",
            "transcript_ready": False,
            "enrichment_ready": status == "available",
        },
        "sport": "football",
        "modality": "video",
        "source_type": "video",
        "retrieval_scope": "knowledge",
        "processing": {
            "status": status,
            "error": error,
            "frame_count": len(frames),
            "segment_count": segments.get("segment_count", 0),
            "timeline_available": bool(frames),
            "segments_available": bool(segments.get("segments")),
            "states": {
                "extraction": "completed" if frames else "failed" if status == "failed" else "partial",
                "segmentation": "completed" if segments.get("segments") else "partial",
                "previews": "pending",
                "export": "pending",
            },
        },
        "timestamps": timestamps,
        "frame_references": [
            {
                "frame_index": frame.get("frame_index"),
                "timestamp_seconds": frame.get("timestamp_seconds"),
                "frame_path": frame.get("frame_path"),
            }
            for frame in frames
        ],
        "segment_references": [
            {
                "segment_id": segment.get("segment_id"),
                "start_time": segment.get("start_time"),
                "end_time": segment.get("end_time"),
                "frame_count": len(segment.get("frame_references", [])),
            }
            for segment in segments.get("segments", [])
        ],
        "export_contract": {
            "ready_for_embeddings": status == "available",
            "ready_for_semantic_indexing": status == "available",
            "ready_for_tactical_enrichment": status == "available",
            "rag_ingested": False,
            "qdrant_collection": "",
        },
        "placeholders": {
            "ocr": {"status": placeholders["ocr_status"], "regions": placeholders["ocr_regions"]},
            "transcript": {"status": placeholders["transcript_status"], "segments": placeholders["transcript_segments"]},
            "vision": {"status": placeholders["vision_status"], "summary": placeholders["visual_summary"]},
            "semantic_summary": placeholders["semantic_summary"],
            "player_detection": placeholders["player_detection"],
            "tactical": placeholders["tactical"],
        },
        "tags": ["football", "video", "preprocessed"],
    }


def write_derived_metadata(manifest: dict[str, Any], timeline: dict[str, Any], segments: dict[str, Any], status: str, error: str = "", session_id: str = "") -> Path:
    payload = derived_metadata(manifest, timeline, segments, status, error, session_id)
    return write_json(METADATA_DIR / f"{manifest['source_id']}_metadata.json", payload)


def generate_contact_sheet(source_id: str, *, columns: int = 5, max_frames: int = 25) -> Path | None:
    if Image is None:
        print("WARN preview skipped: Pillow unavailable")
        return None

    frame_paths = sorted((FRAME_ROOT / source_id).glob("frame_*_ts_*.jpg"))[:max_frames]
    if not frame_paths:
        print("WARN preview skipped: no frames")
        return None

    thumbs = []
    for path in frame_paths:
        with Image.open(path) as image:
            image.thumbnail((240, 135))
            thumbs.append(image.copy())

    width = max(image.width for image in thumbs)
    height = max(image.height for image in thumbs)
    rows = (len(thumbs) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * width, rows * height), "white")
    for index, image in enumerate(thumbs):
        x = (index % columns) * width
        y = (index // columns) * height
        sheet.paste(image, (x, y))

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    output = PREVIEW_DIR / f"{source_id}_contact_sheet.jpg"
    sheet.save(output, quality=85)
    return output


def process_video(video_path: Path, interval_seconds: float, segment_seconds: float, overlap_seconds: float, make_preview: bool, sampling_mode: str = "fixed", dry_run: bool = False, session_id: str = "") -> dict[str, Any]:
    if dry_run:
        return {"status": "dry-run", "video": normalize_path(video_path), "interval": sampling_interval(interval_seconds, sampling_mode), "segment_seconds": segment_seconds}

    manifest = build_manifest(video_path)
    manifest_path = write_manifest(manifest)
    manifest_data = manifest.to_dict()

    if not command_available("ffmpeg"):
        error = "ffmpeg unavailable"
        metadata_path = write_derived_metadata(manifest_data, {"frames": []}, {"segments": [], "segment_count": 0}, "failed", error, session_id)
        update_manifest_processing(manifest.source_id, stage="extraction", status="failed", refs={"metadata": str(metadata_path)}, signature=f"error={error}")
        return {"status": "failed", "video": normalize_path(video_path), "error": error, "manifest": str(manifest_path), "metadata": str(metadata_path)}

    frames = extract_frames(manifest_path, interval_seconds, mode=sampling_mode)
    timeline = build_timeline(manifest.source_id, sampling_interval(interval_seconds, sampling_mode))
    timeline_path = write_timeline(timeline)
    timeline_data = timeline.to_dict()
    segment_path = segment_source(manifest.source_id, segment_seconds, overlap_seconds)
    segment_data = json.loads(segment_path.read_text(encoding="utf-8"))
    metadata_path = write_derived_metadata(manifest_data, timeline_data, segment_data, "available", session_id=session_id)
    preview_path = generate_contact_sheet(manifest.source_id) if make_preview else None
    update_manifest_processing(
        manifest.source_id,
        stage="pipeline",
        status="completed",
        refs={
            "timeline": str(timeline_path),
            "segments": str(segment_path),
            "metadata": str(metadata_path),
            "preview": str(preview_path) if preview_path else "",
        },
        signature=f"interval={interval_seconds};mode={sampling_mode};segment={segment_seconds};overlap={overlap_seconds}",
    )

    return {
        "status": "ok",
        "video": normalize_path(video_path),
        "source_id": manifest.source_id,
        "frames": len(frames),
        "manifest": str(manifest_path),
        "timeline": str(timeline_path),
        "segments": str(segment_path),
        "metadata": str(metadata_path),
        "preview": str(preview_path) if preview_path else "",
    }


def run(input_path: Path, interval_seconds: float, segment_seconds: float, overlap_seconds: float, make_preview: bool, sampling_mode: str = "fixed", dry_run: bool = False, session_id: str = "") -> list[dict[str, Any]]:
    videos = discover_videos(input_path)
    if not videos:
        result = {"status": "failed", "video": normalize_path(input_path), "error": "no supported video files found"}
        print(json.dumps(result, sort_keys=True))
        return [result]

    results = []
    for video in videos:
        try:
            result = process_video(video, interval_seconds, segment_seconds, overlap_seconds, make_preview, sampling_mode, dry_run, session_id)
        except Exception as exc:
            result = {"status": "failed", "video": normalize_path(video), "error": str(exc)}
        print(json.dumps(result, sort_keys=True))
        results.append(result)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run lightweight football video preprocessing.")
    parser.add_argument("--input", required=True, help="Video file or directory")
    parser.add_argument("--interval", type=float, default=3.0, help="Frame interval in seconds")
    parser.add_argument("--mode", choices=["fixed", "sparse", "dense"], default="fixed", help="Frame sampling mode")
    parser.add_argument("--segment-seconds", "--segment-duration", type=float, default=30.0, help="Metadata segment duration in seconds")
    parser.add_argument("--overlap-seconds", type=float, default=0.0, help="Optional segment overlap in seconds")
    parser.add_argument("--force", action="store_true", help="Accepted for CLI consistency; outputs are deterministic/overwritten")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--session-id", default="", help="Existing processing session ID")
    parser.add_argument("--no-session", action="store_true", help="Do not create a processing session")
    parser.add_argument("--preview", action="store_true", help="Generate optional contact-sheet preview if Pillow is available")
    args = parser.parse_args()

    if args.interval <= 0:
        print("FAIL interval must be greater than 0")
        return 2
    if args.segment_seconds <= 0 or args.overlap_seconds < 0 or args.overlap_seconds >= args.segment_seconds:
        print("FAIL segment timing is invalid")
        return 2
    if not command_available("ffprobe"):
        print("WARN ffprobe unavailable; manifests will omit duration/fps/resolution details")

    session = {"session_id": args.session_id} if args.session_id else ({} if args.no_session or args.dry_run else start_session(["manifest", "frames", "timeline", "segments", "metadata", "preview"]))
    session_id = session.get("session_id", "")
    with local_lock("pipeline"):
        results = run(Path(args.input), args.interval, args.segment_seconds, args.overlap_seconds, args.preview, args.mode, args.dry_run, session_id)
    if session_id and not args.dry_run:
        for result in results:
            if result.get("status") == "ok":
                update_session(session_id, processed=result)
            else:
                update_session(session_id, failed=result)
        update_session(session_id, completed=True)
    failures = sum(1 for result in results if result.get("status") != "ok")
    print(f"Summary: processed={len(results)} failed={failures}")
    return 1 if failures == len(results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
