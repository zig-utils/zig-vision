# zig-vision

Pure-Zig agricultural & automated drone vision runtime built exclusively on `zig-tensor`, `zig-image`, and `zig-ml` (installed via Pantry Zig registry) with zero Python, PyTorch, ONNX Runtime, or OpenCV dependencies.

## Features
- Automated two-pass drone perception: MicaSense radiometry, temporal NDVI z-score change detection, GeoTIFF band decode, GSD-aware tiled scanning with NMS + `IoMin >= 0.65` border merging, neural tile scoring, Pass-2 macro waypoint planning, and Pi 5 / IMX500 edge postprocessing
- Pretrained `.safetensors` vision backbones: `DinoV2Encoder` (LayerScale, register tokens, 2D bicubic `pos_embed` interpolation) and multi-stage pyramid `ConvNeXtEncoder`, plus D4 dihedral augmentation and 4-way Test-Time Augmentation (TTA)
- Plant sickness analyzer: EXIF auto-orient, 3x3 field-card CCM calibration, specular dew masking, foreground leaf isolation, chlorosis/necrosis/mildew/rust %, EPPO severity %, lesion mm sizing
- Honest soil surface & VESS 25 cm spade-test analyzer: residue/bare/ponded cover %, GLCM crusting, erosion rills, Hough tramlines, clod granulometry (`D10`/`D50`/`D90`), VESS `Sq1`..`Sq5` + plough-pan + anaerobic mottling
- Persistent cached C99 ABI handles & Bun FFI for inference and pure-Zig calibrated multi-view training
