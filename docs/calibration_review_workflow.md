# Calibration Review Workflow

The calibration review workflow is JSON/Markdown/CLI only.

Run:

```bash
python3 -m projects.multimodal.football.manual_calibration_workflow export --source-id <source_id>
python3 -m projects.multimodal.football.manual_calibration_workflow validate --source-id <source_id> --json
```

Review order:

- Open `<source_id>_frame_review_manifest.json` and choose a high-scoring review candidate.
- Edit that frame's `frames/*_calibration_candidates.json`.
- Add only visually verified `landmark_correspondences`.
- Run validation again.

The workflow does not infer landmarks or solve homography. It records review readiness and validation status only.
