# Detector

The main entry point is `Detector`. Use `DetectorBuilder` when you prefer a fluent setup.

```python
import locus

detector = locus.Detector(
    families=[locus.TagFamily.AprilTag36h11, locus.TagFamily.ArUco4x4_50],
    decimation=2,
    threads=4,
)

batch = detector.detect(img)
```

For multi-frame batch processing and streaming patterns, see [Concurrent detection](../how-to/concurrent_detection.md).

## Thread control

`threads` controls the Rayon worker pool used by both `detect` and `detect_concurrent`:

- `0` or `None` (default) uses Rayon's global pool (`RAYON_NUM_THREADS` or core count).
- `n > 0` creates one scoped `n`-thread pool at detector construction, bounding both frame-level fan-out and intra-frame work.

Detection output is identical for every value of `threads`.

::: locus.Detector
    options:
        members:
            - __init__
            - detect
            - detect_concurrent
            - config
            - set_families

::: locus.DetectorBuilder

::: locus.init_tracy
