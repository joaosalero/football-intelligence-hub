# Advanced CV Foundation

The advanced computer vision foundation is a JSON-first compatibility layer for future object detection, tracking, camera calibration, scene reconstruction, OpenUSD, and Omniverse workflows.

It does not run object detection, tracking, simulation, tactical inference, recommendations, or coaching logic.

## Outputs

Generated manifests live under:

`projects/multimodal/football/outputs/advanced_cv_foundation/<source_id>/`

Primary manifests:

- `<source_id>_entity_foundation_manifest.json`
- `<source_id>_track_foundation_manifest.json`
- `<source_id>_camera_foundation_manifest.json`
- `<source_id>_coordinate_foundation_manifest.json`
- `<source_id>_relationship_foundation_manifest.json`
- `<source_id>_validation.json`
- `<source_id>_summary.json`

## Policy

All records are evidence-only, deterministic, local-only, and provenance-preserving. Candidate records are readiness structures derived from existing frame/OCR/visual evidence.

## Commands

```bash
python3 -m projects.multimodal.football.advanced_cv_foundation export --source-id a7177dc660945c1a --json
python3 -m projects.multimodal.football.advanced_cv_foundation validate --source-id a7177dc660945c1a --json
```
