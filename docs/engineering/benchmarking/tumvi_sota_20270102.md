# TUM-VI `calib-cam1` fisheye benchmark: SOTA comparison (2027-01-02)

Real-camera benchmark on the TUM-VI Benchmark `calib-cam1` sequence
(`dataset-calib-cam1_512_16.tar`, CC BY 4.0, Schubert et al. IROS 2018):
436 16-bit `512×512` frames from a 195° Kannala–Brandt fisheye camera viewing a
6×6 Kalibr AprilGrid (`AprilTag36h11`, 2-bit black border).

Scored with the same GT-free board-homography protocol as EuRoC
(`tools/bench/sota/score.py`), using the published `cam0` Kannala–Brandt
calibration (`dso/camchain.yaml`) and exact Newton–Raphson inversion to
`1e-12` rad within `TUMVI_VALID_RADIUS_PX = 255.0`.

> **Note on common-tag LOO.** No reference detector reached the 20 % recall
> threshold required to populate the reference-defined common-tag set
> (`opencv` and `opencv_subpix` peaked at 8.48 %, `opencv_apriltag` at 0.00 %),
> so `LOO median / p90 (common)` is `—`. Each detector's own LOO median is
> reported in the table (`locus_grid`: 0.054 px across 13,428 detections;
> `locus_standard`: 0.045 px across 1,492 detections; `opencv`: 2.474 px;
> `opencv_subpix`: 2.336 px).

| Run | Value |
| :-- | :-- |
| CPU (lscpu) | AMD Ryzen 7 5800X 8-Core Processor |
| Kernel / rustc | 7.0.0-48-generic / rustc 1.92.0 (ded5c06cf 2025-12-08) |
| Locus git rev | `d7887bd72832` |
| References | OpenCV 4.10.0, aruco_nano `961b18b` (unpatched) |
| Images | 436 (stride 1) |
| Threads | 1 per detector (`taskset -c 0`, `RAYON_NUM_THREADS=1` / `cv::setNumThreads(1)`) |
| Timing | best of 3 per image, decode excluded; valid (detectors run serially) |
| Locus extension | `crates/locus-py/locus/locus.abi3.so` (`--release`, mtime 2027-01-02T04:22:26+00:00): `locus_grid`, `locus_high_accuracy`, `locus_standard` |

Ground-truth-free protocol (see `tools/bench/sota/score.py`): 436 frames with a
pooled board fit (`reference_pool`: `locus_grid`, `locus_standard`);
leave-one-tag-out corner error on 0 (frame, tag) pairs common to every
reference detector with >= 20 % recall.

| Detector | Recall % | Precision % | FP | ms/img | LOO median px (common) | LOO p90 px (common) | LOO median px (own) |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| `locus_grid` | 89.04 | 99.99 | 1 | 7.4 | — | — | 0.054 |
| `locus_standard` | 10.15 | 100.00 | 0 | 3.3 | — | — | 0.045 |
| `opencv` | 8.48 | 100.00 | 0 | 6.5 | — | — | 2.474 |
| `opencv_subpix` | 8.48 | 100.00 | 0 | 8.9 | — | — | 2.336 |
| `locus_high_accuracy` | 0.00 | 0.00 | 11 | 1.0 | — | — | nan |
| `opencv_apriltag` | 0.00 | 0.00 | 68 | 17.4 | — | — | nan |

### Win table — `locus_standard` vs best reference (`aruco_nano`, `opencv`, `opencv_subpix`, `opencv_apriltag`)

| Metric | Locus | Best reference | Reference value | Margin | Verdict |
| :-- | --: | :-- | --: | --: | :-: |
| Recall % | 10.15 | `opencv` | 8.48 | +1.68 | ✅ |
| Precision % | 100.00 | `opencv` | 100.00 | +0.00 | ✅ |
| LOO px, common tags (median) | — | — | — | — | — |
| LOO px, common tags (p90) | — | — | — | — | — |
| ms/img | 3.3 | `opencv` | 6.5 | -3.2 | ✅ |

Unsupported as published (not run, never patched):

- **aruco_nano** — 2-bit black border (Kalibr AprilGrid): its bit grid is hard-coded to `markerSize + 2`
- **apriltag3** — 2-bit black border (Kalibr AprilGrid): `tag36h11` layout fixes a 1-bit border
