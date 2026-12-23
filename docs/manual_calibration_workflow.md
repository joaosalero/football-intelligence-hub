# Manual Calibration Workflow

The manual calibration workflow prepares human-editable JSON templates for pitch landmark entry.

It does not infer landmarks, solve homography, calibrate a camera, or assign tactical meaning.

Outputs live under:

`projects/multimodal/football/outputs/manual_calibration/<source_id>/`

Main files:

- `<source_id>_landmark_catalog.json`
- `<source_id>_pitch_landmark_schema.json`
- `<source_id>_calibration_template.json`
- `<source_id>_frame_review_manifest.json`
- `<source_id>_landmark_review_manifest.json`
- `<source_id>_homography_solve_readiness.json`
- `<source_id>_homography_dry_run_contract.json`
- `<source_id>_calibration_workflow_readiness.json`
- `<source_id>_summary.json`
- `frames/*_calibration_candidates.json`

Manual entries must be reviewed evidence. Guessed pitch points should not be entered.

Regeneration preserves existing `landmark_correspondences` in frame candidate files.
