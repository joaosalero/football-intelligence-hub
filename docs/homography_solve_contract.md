# Homography Solve Contract

The homography dry-run contract defines future solver inputs and outputs without executing a solver.

Current behavior:

- if fewer than four valid manual correspondences exist for one frame, status is `insufficient_points`
- output matrix remains `null`
- reprojection error remains `null`

Future solver execution requires explicit reviewed manual points, non-duplicate labels, valid image coordinates, and valid pitch reference coordinates.

No homography should be solved from OCR boxes, visual guesses, or inferred pitch geometry.
