# Scene Coordinate Mapping

Scene coordinate mapping exports existing coordinate observations into a portable mapping contract.

Current mappings include:

- frame ref
- segment ref
- timestamp
- source kind
- pixel bounding box
- normalized bounding box
- placeholder pitch coordinates
- placeholder scene coordinates

Pitch and scene coordinates remain `null` until camera calibration or homography solving is available.

The mapping is OpenUSD-ready and Omniverse-ready at the JSON contract level only.
