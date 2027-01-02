# locus-tag

[![CI](https://github.com/NoeFontana/locus-tag/actions/workflows/ci.yml/badge.svg)](https://github.com/NoeFontana/locus-tag/actions/workflows/ci.yml)
[![Docs](https://github.com/NoeFontana/locus-tag/actions/workflows/docs.yml/badge.svg)](https://noefontana.github.io/locus-tag/latest/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](#license)

Locus detects AprilTag and ArUco markers, as well as AprilGrid and ChArUco boards. It is written in Rust with zero-copy NumPy bindings for Python, releases the GIL during detection, and avoids heap allocation inside `detect()`.

> [!WARNING]
> **Pre-1.0 / experimental.** The API may break before `1.0.0`, distortion-model support is slated for a redesign, and real-camera validation is still expanding (EuRoC and TUM-VI are benchmarked today). Permissively licensed real-camera datasets are welcome—open an issue to share one.

## Quick start

```python
import cv2
import locus

img = cv2.imread("tags.jpg", cv2.IMREAD_GRAYSCALE)
detector = locus.Detector(families=[locus.TagFamily.AprilTag36h11])

batch = detector.detect(img)
print(batch.ids)  # (N,) int32
print(batch.corners.shape)  # (N, 4, 2) float32
```

Pass camera intrinsics and the physical tag side length (meters) for 6-DOF pose:

```python
intrinsics = locus.CameraIntrinsics(fx=800.0, fy=800.0, cx=640.0, cy=360.0)
batch = detector.detect(img, intrinsics=intrinsics, tag_size=0.10)

if batch.poses is not None:
    print(batch.poses[0])  # [tx, ty, tz, qw, qx, qy, qz]
```

## Installation

```bash
pip install locus-tag
```

The PyPI wheel targets rectified (pinhole) imagery. For Brown–Conrady or Kannala–Brandt fisheye cameras, build from source following [Install with distortion support](https://noefontana.github.io/locus-tag/latest/how-to/install-with-distortion/).

## Supported markers & requirements

- **Tag families:** AprilTag (`16h5`, `36h11`) and ArUco (`4x4_50`, `4x4_100`, `6x6_250`, `mip_36h12`). To compile in another family, see [Add a custom dictionary](https://noefontana.github.io/locus-tag/latest/how-to/add_dictionary/).
- **Boards:** AprilGrid and ChArUco over those families.
- **Python:** 3.11+ (`abi3` wheels).
- **Platforms:** prebuilt wheels for Linux (`x86_64`, `aarch64`, glibc + musl), macOS (Intel + Apple Silicon), and Windows (`x64`).

## Documentation

- [User guide](https://noefontana.github.io/locus-tag/latest/tutorials/guide/) — profiles, configuration, and pose estimation
- [Python API reference](https://noefontana.github.io/locus-tag/latest/reference/api/)
- [Rust API reference (docs.rs)](https://docs.rs/locus-core)
- [Performance & benchmarks](https://noefontana.github.io/locus-tag/latest/explanation/performance/)
- [Architecture & coordinates](https://noefontana.github.io/locus-tag/latest/explanation/architecture/)
- [Contributing & engineering workflow](https://noefontana.github.io/locus-tag/latest/engineering/workflow/)

## License

Dual-licensed under [Apache 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT).
