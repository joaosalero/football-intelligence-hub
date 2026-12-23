# Homography Readiness Scoring

Homography readiness is based on explicit manual correspondences.

Required for future solve readiness:

- at least four valid correspondences on one frame
- no duplicate landmark labels within that frame
- valid `image_pixel_xy`
- valid `normalized_image_xy`
- valid `pitch_reference_xy`
- sufficient normalized point distribution

The readiness report includes a deterministic readiness score, point-distribution status, validation errors, and remaining blockers.

The workflow does not compute a homography matrix. `output_matrix` remains `null` until a reviewed solver pack is explicitly introduced.
