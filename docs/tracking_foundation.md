# Tracking Foundation

Tracking foundation manifests describe readiness structures only.

Current records:

- `track_candidate`: one evidence observation prepared for future association.
- `track_window`: segment-level window for future tracking.
- `temporal_link`: frame-to-frame linkage from existing temporal evidence.

No identity association, player tracking, ball tracking, motion model, or multi-frame tracker is executed.

Tracking records preserve frame, segment, timestamp, provenance, evidence, and lineage refs so a future tracker can attach outputs without changing existing visual evidence contracts.
