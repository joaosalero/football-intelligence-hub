from __future__ import annotations

import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi"}
HASH_CHUNK_SIZE = 1024 * 1024


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_path(path: str | Path) -> str:
    return str(Path(path).expanduser().resolve())


def command_available(name: str) -> bool:
    return shutil.which(name) is not None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


@contextmanager
def local_lock(name: str, root: Path | None = None):
    lock_root = root or Path(__file__).resolve().parent / "outputs" / "locks"
    lock_root.mkdir(parents=True, exist_ok=True)
    lock_path = lock_root / f"{name}.lock"
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"lock already exists: {lock_path}") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(utc_now())
        yield lock_path
    finally:
        lock_path.unlink(missing_ok=True)


def readiness_state(*, has_manifest: bool = False, has_frames: bool = False, has_segments: bool = False, has_metadata: bool = False, has_export: bool = False, has_snapshot: bool = False) -> dict[str, bool]:
    return {
        "preprocessing_ready": has_manifest and has_frames and has_segments and has_metadata,
        "enrichment_ready": has_segments and has_metadata,
        "indexing_ready": has_metadata or has_export,
        "archive_ready": has_snapshot or (has_manifest and has_segments and has_metadata),
    }


def discover_videos(input_path: Path) -> list[Path]:
    path = input_path.expanduser().resolve()
    if path.is_file():
        return [path] if path.suffix.lower() in VIDEO_EXTENSIONS else []
    if path.is_dir():
        return sorted(
            candidate
            for candidate in path.rglob("*")
            if candidate.is_file() and candidate.suffix.lower() in VIDEO_EXTENSIONS
        )
    return []
