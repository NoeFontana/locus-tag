# Install with distortion support

The PyPI wheel (`pip install locus-tag`) is built without the `non_rectified` Cargo feature, so it only supports the ideal pinhole model. To detect markers in unrectified images (Brown–Conrady polynomial or Kannala–Brandt fisheye), build from source with `non_rectified` enabled.

## Prerequisites

- Stable **Rust toolchain** ([rustup](https://rustup.rs/))
- A C compiler (for native dependencies of `numpy` / `pyo3`)
- Python 3.11+ with `pip` or `uv`

## Build and install

Pass `--features locus-py/non_rectified` through `MATURIN_PEP517_ARGS` and disable binary wheels:

```bash
MATURIN_PEP517_ARGS="--features locus-py/non_rectified" \
    pip install --no-binary=locus-tag --force-reinstall locus-tag
```

With `uv`:

```bash
MATURIN_PEP517_ARGS="--features locus-py/non_rectified" \
    uv pip install --no-binary=locus-tag --reinstall locus-tag
```

## Verify

```python
import locus

assert locus.HAS_NON_RECTIFIED
assert hasattr(locus.DistortionModel, "BrownConrady")
assert hasattr(locus.DistortionModel, "KannalaBrandt")
```

## Usage

```python
from locus import CameraIntrinsics, DistortionModel

# Brown-Conrady polynomial distortion (OpenCV convention)
intrinsics = CameraIntrinsics(
    fx=800.0,
    fy=800.0,
    cx=640.0,
    cy=360.0,
    distortion_model=DistortionModel.BrownConrady,
    dist_coeffs=[-0.3, 0.1, 0.001, -0.002, 0.0],  # [k1, k2, p1, p2, k3]
)

# Kannala-Brandt equidistant fisheye
fisheye = CameraIntrinsics(
    fx=380.0,
    fy=380.0,
    cx=320.0,
    cy=240.0,
    distortion_model=DistortionModel.KannalaBrandt,
    dist_coeffs=[0.1, -0.01, 0.001, 0.0],  # [k1, k2, k3, k4]
)
```

## Handling `LocusFeatureError`

Accessing `BrownConrady` or `KannalaBrandt` on the default PyPI wheel raises `LocusFeatureError` with the reinstall command:

```python
import locus

try:
    model = locus.DistortionModel.BrownConrady
except locus.LocusFeatureError:
    model = locus.DistortionModel.Pinhole
```

## Why not a separate PyPI package?

Both packages would ship the same `locus.abi3.so` extension module and overwrite each other on install. Building the sdist with a Cargo feature avoids that conflict while keeping the default wheel small.
