# Locus

Fast AprilTag, ArUco, AprilGrid, and ChArUco detection in Rust with zero-copy NumPy bindings for Python. Detection releases the GIL and uses per-frame arena memory instead of heap allocation in `detect()`.

!!! warning "Pre-1.0 status"
    The API may break before `1.0.0`, and distortion-model support is slated for a redesign. Don't rely on API stability yet.

## Install

```bash
pip install locus-tag
```

Prebuilt wheels target rectified (pinhole) cameras. For Brown–Conrady or Kannala–Brandt distortion, see [Install with distortion support](how-to/install-with-distortion.md).

## Quick start

```python
import cv2
import locus

img = cv2.imread("tags.jpg", cv2.IMREAD_GRAYSCALE)
detector = locus.Detector(families=[locus.TagFamily.AprilTag36h11])

batch = detector.detect(img)
print(batch.ids)  # (N,) int32
print(batch.corners.shape)  # (N, 4, 2) float32

# Optional 6-DOF pose (meters)
intrinsics = locus.CameraIntrinsics(fx=800.0, fy=800.0, cx=640.0, cy=360.0)
batch = detector.detect(img, intrinsics=intrinsics, tag_size=0.10)
if batch.poses is not None:
    print(batch.poses[0])  # [tx, ty, tz, qw, qx, qy, qz]
```

## Where to go next

| Section | What's inside |
| :--- | :--- |
| [User guide](tutorials/guide.md) | Profiles, nested configuration, and pose estimation |
| [How-to guides](how-to/concurrent_detection.md) | Concurrent batching, Rerun debugging, distortion builds, custom dictionaries |
| [Python API reference](reference/api.md) | Complete `locus` reference generated from docstrings |
| [Rust API reference (docs.rs)](https://docs.rs/locus-core) | `locus-core` crate documentation for Rust callers |
| [Explanation & benchmarks](explanation/performance.md) | Architecture, pipeline, coordinates, memory model, and benchmark results |
