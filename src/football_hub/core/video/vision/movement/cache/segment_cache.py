from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

try:
    from ....registry_helpers import load_json_file
except ImportError:
    from registry_helpers import load_json_file


def movement_run_cache_key(temporal_items: list[dict[str, Any]], continuity_threshold: float, motion_split_threshold: float) -> str:
    parts = [
        item.get("cache", {}).get("sequence_cache_key", "")
        or item.get("temporal_id", "")
        or item.get("frame_id", "")
        for item in temporal_items
    ]
    seed = f"{continuity_threshold:.6f}|{motion_split_threshold:.6f}|" + "|".join(parts)
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def segment_hash(segment_items: list[dict[str, Any]]) -> str:
    seed = "|".join(item.get("temporal_id", "") or item.get("frame_id", "") for item in segment_items)
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def load_cached_manifest(path: Path, cache_key: str) -> dict[str, Any] | None:
    payload = load_json_file(path, warn=False)
    if not payload:
        return None
    if payload.get("cache", {}).get("movement_cache_key", "") != cache_key:
        return None
    if not isinstance(payload.get("segments"), list):
        return None
    return payload

