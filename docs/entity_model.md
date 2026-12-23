# Entity Model

Entity foundation records are candidate-only structures.

Supported entity types:

- `player_candidate`
- `ball_candidate`
- `referee_candidate`
- `scene_object_candidate`
- `scoreboard_candidate`
- `overlay_candidate`

Only candidates grounded in existing evidence are emitted. Current candidates come from OCR classifications and frame evidence. Player, ball, and referee candidate schemas are present for future model output, but no detector is installed or executed.

Each candidate preserves:

- frame ref
- segment ref
- timestamp
- OCR text where applicable
- pixel and normalized bounding boxes where available
- confidence from source OCR
- provenance refs
- evidence refs
- lineage refs

Entity records are not tactical labels and are not tracked identities.
