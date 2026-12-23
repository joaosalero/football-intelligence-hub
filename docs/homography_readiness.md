# Homography Readiness

Homography readiness records whether there are enough explicit calibration points to solve an image-to-pitch transform.

Current status:

- required point count: `4`
- available explicit pitch landmark points: `0`
- homography solved: `false`

The system intentionally does not solve homography from OCR boxes, player locations, or visual guesses. It requires explicit image-to-pitch correspondences to avoid false precision.

Future safe inputs include manually reviewed pitch corners, line intersections, or calibration targets with provenance refs.
