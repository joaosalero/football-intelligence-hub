from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

try:
    from ..utils import command_available, sha256_file, utc_now, write_json
    from .schemas import frame_record
except ImportError:
    from utils import command_available, sha256_file, utc_now, write_json
    from schemas import frame_record


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "datasets"


def stable_ingestion_id(source_video: Path) -> str:
    stat = source_video.stat()
    seed = f"{source_video.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")
    return f"vision_ingestion_{hashlib.sha256(seed).hexdigest()[:16]}"


def dataset_id_for_source(source_video: Path, dataset_id: str = "") -> str:
    if dataset_id:
        return dataset_id
    return source_video.stem.replace(" ", "_").replace("/", "_")


def vision_layout(dataset_id: str, ingestion_id: str) -> dict[str, Path]:
    root = DATASET_ROOT / dataset_id / "vision"
    return {
        "root": root,
        "source": root / "source",
        "frames": root / "frames" / ingestion_id,
        "metadata": root / "metadata" / ingestion_id,
        "logs": root / "logs",
    }


def log_event(log_path: Path, event: str, **payload: Any) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"created_at": utc_now(), "event": event, **payload}
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def validate_source_video(source_video: Path, max_size_bytes: int = 0) -> list[dict[str, Any]]:
    errors = []
    if not source_video.exists():
        return [{"error": "missing_video", "path": str(source_video)}]
    if not source_video.is_file():
        return [{"error": "video_path_not_file", "path": str(source_video)}]
    if source_video.suffix.lower() != ".mp4":
        errors.append({"error": "unsupported_video_extension", "path": str(source_video), "suffix": source_video.suffix.lower()})
    size = source_video.stat().st_size
    if size <= 0:
        errors.append({"error": "empty_video_file", "path": str(source_video)})
    if max_size_bytes and size > max_size_bytes:
        errors.append({"error": "video_file_too_large", "path": str(source_video), "size_bytes": size, "max_size_bytes": max_size_bytes})
    return errors


def _clear_frames(frame_dir: Path) -> None:
    frame_dir.mkdir(parents=True, exist_ok=True)
    for path in frame_dir.glob("frame_*.jpg"):
        path.unlink()


def _extract_with_opencv(source_video: Path, frame_dir: Path, fps: float) -> list[Path]:
    try:
        import cv2  # type: ignore
    except ImportError:
        return []
    capture = cv2.VideoCapture(str(source_video))
    if not capture.isOpened():
        raise RuntimeError("opencv could not open video")
    source_fps = capture.get(cv2.CAP_PROP_FPS) or fps
    interval = max(int(round(source_fps / fps)), 1)
    frames = []
    index = 0
    written = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % interval == 0:
            frame_path = frame_dir / f"frame_{written:06d}.jpg"
            if not cv2.imwrite(str(frame_path), frame):
                raise RuntimeError(f"opencv failed to write frame: {frame_path}")
            frames.append(frame_path)
            written += 1
        index += 1
    capture.release()
    return frames


def _extract_with_ffmpeg(source_video: Path, frame_dir: Path, fps: float) -> list[Path]:
    if not command_available("ffmpeg"):
        raise RuntimeError("ffmpeg unavailable")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_video),
        "-vf",
        f"fps={fps}",
        "-q:v",
        "2",
        str(frame_dir / "frame_%06d.jpg"),
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError((result.stderr or f"ffmpeg failed with exit code {result.returncode}").strip())
    return sorted(frame_dir.glob("frame_*.jpg"))


def extract_frames(source_video: Path, frame_dir: Path, fps: float) -> tuple[str, list[Path]]:
    if fps <= 0:
        raise ValueError("fps must be greater than 0")
    _clear_frames(frame_dir)
    try:
        frames = _extract_with_opencv(source_video, frame_dir, fps)
    except RuntimeError:
        frames = []
    if frames:
        return "opencv", frames
    _clear_frames(frame_dir)
    return "ffmpeg", _extract_with_ffmpeg(source_video, frame_dir, fps)


def write_frame_metadata(
    *,
    ingestion_id: str,
    dataset_id: str,
    source_video: Path,
    frames: list[Path],
    metadata_dir: Path,
    fps: float,
    extractor: str,
) -> dict[str, Any]:
    metadata_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for index, frame_path in enumerate(frames):
        timestamp = round(index / fps, 6)
        checksum = sha256_file(frame_path)
        record = frame_record(
            ingestion_id=ingestion_id,
            frame_index=index,
            timestamp=timestamp,
            source_video=source_video,
            frame_path=frame_path,
            extraction_fps=fps,
            checksum=checksum,
        )
        records.append(record)
        write_json(metadata_dir / f"{record['frame_id'].split(':')[-1]}.json", record)
    manifest = {
        "schema_version": "football_vision_frame_manifest_v1",
        "created_at": utc_now(),
        "dataset_id": dataset_id,
        "ingestion_id": ingestion_id,
        "source_video": str(source_video.resolve()),
        "extractor": extractor,
        "extraction_fps": fps,
        "frame_count": len(records),
        "frames": records,
    }
    write_json(metadata_dir / "frames_manifest.json", manifest)
    return manifest
