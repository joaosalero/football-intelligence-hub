# Camera Calibration Readiness

Camera calibration readiness captures what is known about the source camera without solving calibration.

Current supported fields:

- image width and height
- aspect ratio
- sampled frame count
- timecode policy
- source interval
- lens model placeholder
- intrinsics status
- extrinsics status
- calibration requirements

Calibration is not executed because explicit pitch landmark correspondences, camera intrinsics, camera extrinsics, and lens distortion data are not available.

The manifest is evidence-only and preserves provenance, evidence, and lineage refs.
