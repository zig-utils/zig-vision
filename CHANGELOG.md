# Changelog

## v0.4.0 (2026-12-31)

[Compare changes](https://github.com/zig-utils/zig-vision/compare/v0.3.1...v0.4.0)

### Features

- **capi**: expose Patch-CAM, Global+Lesion zoom, 5-band GeoTIFF, and online few-shot prototypes ([`368f362`](https://github.com/zig-utils/zig-vision/commit/368f36259bfa5f30d2e203cfa04f33fa05b2e880)) by [@chrisbbreuer](https://github.com/chrisbbreuer)
- **vision**: add native high-res lesion crop extractor and trained Patch-CAM heatmap ([`839d579`](https://github.com/zig-utils/zig-vision/commit/839d579c0a63f4056fa2d2e0ebc121d8398a07cb)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)

## v0.3.1 (2026-12-31)

[Compare changes](https://github.com/zig-utils/zig-vision/compare/v0.3.0...v0.3.1)

### Bug Fixes

- **saliency**: preserve interior leaf lesions and fuse DINOv2 CLS-patch with agronomic saliency ([`c99900f`](https://github.com/zig-utils/zig-vision/commit/c99900fa49f06180d05665e46bfb2b9acb15d786)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)

## v0.3.0 (2026-12-31)

[Compare changes](https://github.com/zig-utils/zig-vision/compare/v0.2.0...v0.3.0)

### Features

- **capi**: expose 5-band multispectral change, crop stand/row-weed FFI, and upgrade zig-ml@0.2.0 ([`4fef07e`](https://github.com/zig-utils/zig-vision/commit/4fef07e5dceda9fe1e510c14b5cd19015cec73a7)) by [@chrisbbreuer](https://github.com/chrisbbreuer)
- **drone**: add 5-band NDRE/OSAVI/GNDVI/CWSI radiometry and crop stand/row-weed analyzer ([`bd41f70`](https://github.com/zig-utils/zig-vision/commit/bd41f7086f4153bcac0eefb02c0425bcd7aa26ad)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Bug Fixes

- **saliency**: foreground-masked DINOv2 saliency with baseline subtraction and peak BFS hotspot box ([`befeabd`](https://github.com/zig-utils/zig-vision/commit/befeabde1d99825f2f09ccb97d3126ec67f3949f)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)
