from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from ..registry_helpers import load_json_file
    from .services import DATASET_ROOT
    from .movement.validators.movement_checks import validate_movement_segments
    from .temporal.validators.temporal_checks import validate_temporal_contexts
except ImportError:
    from registry_helpers import load_json_file
    from services import DATASET_ROOT
    from movement.validators.movement_checks import validate_movement_segments
    from temporal.validators.temporal_checks import validate_temporal_contexts


def validate_vision_dataset(dataset_id: str = "") -> dict[str, list[dict[str, Any]]]:
    roots = [DATASET_ROOT / dataset_id / "vision"] if dataset_id else sorted(DATASET_ROOT.glob("*/vision"))
    corrupted_video_refs = []
    empty_extractions = []
    missing_frame_refs = []
    missing_semantic_metadata = []
    corrupted_semantic_json = []
    descriptor_mismatches = []
    semantic_cache_mismatches = []
    movement_report = validate_movement_segments(dataset_id)
    temporal_report = validate_temporal_contexts(dataset_id)
    for root in roots:
        if not root.exists():
            continue
        for ingestion_path in sorted((root / "metadata").glob("*/ingestion.json")):
            ingestion = load_json_file(ingestion_path, warn=False)
            source_video = Path(ingestion.get("source_video", ""))
            if not source_video.is_file():
                corrupted_video_refs.append({"ingestion_ref": str(ingestion_path), "source_video": str(source_video), "error": "source video missing"})
            manifest = load_json_file(ingestion.get("frame_manifest_ref", ""), warn=False)
            frames = manifest.get("frames", []) if isinstance(manifest, dict) else []
            if ingestion.get("status") == "completed" and not frames:
                empty_extractions.append({"ingestion_ref": str(ingestion_path), "error": "completed ingestion has no frames"})
            for frame in frames:
                frame_path = Path(frame.get("frame_path", ""))
                if not frame_path.is_file():
                    missing_frame_refs.append({"frame_id": frame.get("frame_id", ""), "frame_path": str(frame_path)})
            semantic_manifest_path = root / "semantic" / ingestion_path.parent.name / "semantic_manifest.json"
            semantic_manifest = load_json_file(semantic_manifest_path, warn=False)
            if ingestion.get("status") == "completed" and frames and not semantic_manifest:
                missing_semantic_metadata.append({"ingestion_ref": str(ingestion_path), "semantic_manifest_ref": str(semantic_manifest_path)})
            semantic_refs = semantic_manifest.get("semantic_refs", []) if isinstance(semantic_manifest, dict) else []
            for semantic_ref in semantic_refs:
                semantic_path = Path(semantic_ref)
                semantic = load_json_file(semantic_path, warn=False)
                if not semantic:
                    corrupted_semantic_json.append({"semantic_ref": semantic_ref, "error": "missing_or_invalid_json"})
                    continue
                descriptors = semantic.get("descriptors", {})
                if not isinstance(descriptors, dict) or not descriptors:
                    descriptor_mismatches.append({"semantic_ref": semantic_ref, "error": "missing_descriptors"})
                if semantic.get("cache", {}).get("cache_key", "") != semantic.get("frame_checksum", ""):
                    semantic_cache_mismatches.append({"semantic_ref": semantic_ref, "error": "cache_key_checksum_mismatch"})
    return {
        "corrupted_video_refs": corrupted_video_refs,
        "empty_vision_extractions": empty_extractions,
        "missing_vision_frame_refs": missing_frame_refs,
        "missing_frame_semantic_metadata": missing_semantic_metadata,
        "corrupted_frame_semantic_json": corrupted_semantic_json,
        "frame_descriptor_mismatches": descriptor_mismatches,
        "frame_semantic_cache_mismatches": semantic_cache_mismatches,
        **temporal_report,
        **movement_report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate minimal football vision ingestion artifacts.")
    parser.add_argument("--dataset-id", default="")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = validate_vision_dataset(args.dataset_id)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for key, value in report.items():
            print(f"{key}={len(value)}")
    return 0 if not any(report.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
