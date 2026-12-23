# Landmark Catalog

The canonical catalog lives in:

`outputs/manual_calibration/<source_id>/<source_id>_landmark_catalog.json`

Supported labels:

- `center_circle_left`
- `center_circle_right`
- `halfway_line_top`
- `halfway_line_bottom`
- `penalty_area_corner`
- `goal_area_corner`
- `touchline_intersection`

Each label is a calibration reference label only. It is not a tactical annotation, object detection label, tracking class, or recommendation signal.

Validation requires valid image coordinates, valid pitch coordinates, no duplicate labels within a frame, and enough spatial distribution for future homography solving.
