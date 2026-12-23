# Camera Foundation

Camera foundation manifests capture source image geometry and calibration placeholders.

Current fields include:

- image width and height
- aspect ratio
- source frame count
- calibration status
- intrinsics placeholder
- extrinsics placeholder
- provenance refs
- evidence refs
- lineage refs

No camera calibration, lens estimation, homography, or 3D reconstruction is performed.

This layer exists so future calibration outputs can attach to a stable contract.
