from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

try:
    from ....registry_helpers import load_json_file
except ImportError:
    from registry_helpers import load_json_file


def sequence_cache_key(previous_item: dict[str, Any] | None, current_item: dict[str, Any], next_item: dict[str, Any] | None) -> str:
    parts = [
        (previous_item or {}).get("frame_checksum", ""),
        current_item.get("frame_checksum", ""),
        (next_item or {}).get("frame_checksum", ""),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def temporal_output_path(temporal_dir: Path, semantic_item: dict[str, Any]) -> Path:
    frame_index = int(semantic_item.get("frame_index") or 0)
    return temporal_dir / f"frame_{frame_index:06d}_temporal.json"


def load_cached_temporal(path: Path, cache_key: str) -> dict[str, Any] | None:
    payload = load_json_file(path, warn=False)
    if not payload:
        return None
    if payload.get("cache", {}).get("sequence_cache_key", "") != cache_key:
        return None
    if not isinstance(payload.get("temporal_context"), dict):
        return None
    return payload

