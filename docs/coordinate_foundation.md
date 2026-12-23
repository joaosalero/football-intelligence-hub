# Coordinate Foundation

Coordinate foundation manifests define coordinate systems for current and future CV outputs.

Supported systems:

- pixel coordinates
- normalized image coordinates
- future scene coordinates

Current OCR boxes include pixel coordinates and normalized image coordinates. Scene coordinates remain `null` until camera calibration or reconstruction exists.

Coordinate records are evidence-only and preserve frame, segment, timestamp, provenance, evidence, and lineage refs.
