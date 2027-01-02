# User guide

How to pick a profile, tweak detection settings, and estimate 6-DOF poses with Locus.

## Pick a profile

Three JSON profiles are embedded in the wheel: `standard`, `grid`, and `high_accuracy`.

```python
import locus

detector = locus.Detector(profile="standard")  # default
batch = detector.detect(img)
```

Orchestration options (`decimation`, `threads`, `families`, `max_concurrent_frames`) sit outside the profile because they control *how* the detector runs rather than *what* it looks for:

```python
detector = locus.Detector(
    profile="standard",
    decimation=2,  # 4x fewer pixels to segment
    families=[locus.TagFamily.AprilTag36h11],
)
```

## What each profile does

### `standard` (default)

Tuned for general detection on real cameras:

- Sharpens the image, thresholds with `TileMidExtreme`, and labels dark regions with **4-connectivity** so diagonally touching squares stay separate.
- Decodes candidates **first** from contour corners, then refines and re-decodes only those that decode (or nearly do), checking each marker's dark border ring.
- Runs `decoder.corner_subpix` on undistorted images: gradient-orthogonality junctions fused with whole-edge lines, plus per-marker photometric inset calibration.
- Rejects markers clipped by the image border.

See the [pipeline explanation](../explanation/pipeline.md) for details.

### `grid`

For calibration boards and low-contrast prints. Same 4-connectivity, decode-first order, ring check, and corner stage as `standard`, except:

- Keeps the blob-shape quad gates (`min_fill_ratio` 0.10, `min_density` 0.15, `max_elongation` 20).
- Disables sharpening.
- Lowers contrast gates (`decoder.min_contrast` 10 vs 20, `quad.min_edge_score` 2 vs 4).

```python
detector = locus.Detector(profile="grid")
```

### `high_accuracy`

For isolated high-resolution tags where pose tail accuracy matters. Uses `EdLines` quads for well-resolved tags (ContourRdp + ERF below 2.5 px/bit), skips `corner_subpix` and the ring check, and uses 8-connectivity. When given camera intrinsics and `tag_size`, it also runs **model-edge pose refinement** against internal bit-grid edges.

```python
detector = locus.Detector(profile="high_accuracy")
```

## Tweak a profile

Every detection parameter lives in one of five nested groups: `threshold`, `quad`, `decoder`, `pose`, and `segmentation`. Load a profile, edit the dict (or mutate the Pydantic model), validate, and pass it to `Detector`:

```python
base = locus.DetectorConfig.from_profile("standard").model_dump()
base["threshold"]["tile_size"] = 16
base["quad"]["min_area"] = 16
base["decoder"]["min_contrast"] = 10.0

custom = locus.DetectorConfig.model_validate(base)
detector = locus.Detector(config=custom)
```

`model_validate` enforces ranges and cross-group rules (for example, `EdLines` cannot be paired with `Erf` refinement) before Rust builds the detector.

## Load a custom profile from JSON

Keep tuned configs under version control and load them with `from_profile_json`:

```python
from pathlib import Path
import locus

cfg = locus.DetectorConfig.from_profile_json(Path("my_profile.json").read_text())
detector = locus.Detector(config=cfg)
```

Copy `crates/locus-core/profiles/standard.json` as a starting point. `schemas/profile.schema.json` provides editor autocomplete and validation.

## Narrow the tag families

Searching fewer families reduces decoding work and lowers latency:

```python
detector.set_families(
    [
        locus.TagFamily.AprilTag36h11,
        locus.TagFamily.ArUco4x4_50,
    ]
)
```

## Estimate 6-DOF pose

Pass `CameraIntrinsics` and the physical tag side length in meters. Locus seeds pose with IPPE-Square and refines it with weighted Levenberg–Marquardt using per-corner structure-tensor uncertainty:

```python
intrinsics = locus.CameraIntrinsics(fx=800.0, fy=800.0, cx=640.0, cy=360.0)
batch = detector.detect(img, intrinsics=intrinsics, tag_size=0.16)

if batch.poses is not None:
    for tag_id, pose in zip(batch.ids, batch.poses, strict=True):
        t = pose[:3]  # [tx, ty, tz] in meters
        q = pose[3:]  # [qw, qx, qy, qz] (Hamilton, scalar first)
        print(f"tag {tag_id}: t={t}, q={q}")
```

`batch.poses` has shape `(N, 7)` (`float32`), or `None` when intrinsics or `tag_size` are omitted. See [Coordinate conventions](../explanation/coordinates.md) for frame definitions.

### Board poses and covariance

For multi-tag calibration boards (AprilGrid or ChArUco), use `BoardEstimator` or `CharucoRefiner`. Their results include `board_pose` (`(7,) float64`) and the 6×6 body-frame $\mathfrak{se}(3)$ pose covariance `board_cov` (`(6, 6) float64`). See the [Boards API reference](../reference/boards.md).
