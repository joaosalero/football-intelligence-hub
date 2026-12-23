from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from ...registry_helpers import load_json_file
except ImportError:
    from registry_helpers import load_json_file


def semantic_output_path(semantic_dir: Path, frame: dict[str, Any]) -> Path:
    index = int(frame.get("frame_index") or 0)
    return semantic_dir / f"frame_{index:06d}_semantic.json"


def load_cached_semantic(path: Path, frame_checksum: str) -> dict[str, Any] | None:
    payload = load_json_file(path, warn=False)
    if not payload:
        return None
    if payload.get("frame_checksum") != frame_checksum:
        return None
    descriptors = payload.get("descriptors")
    if not isinstance(descriptors, dict):
        return None
    return payload
