# Concurrent detection

Use `max_concurrent_frames` to control how many frames `detect_concurrent` runs in parallel via Rayon:

| `max_concurrent_frames` | Behavior |
| :--- | :--- |
| `1` (default) | Sequential. `detect_concurrent` processes one frame at a time. |
| `> 1` | Parallel. Up to `n` frame contexts run concurrently. |

`threads` and `max_concurrent_frames` are independent:

- `threads=0` (default) uses Rayon's global pool (`RAYON_NUM_THREADS` or core count).
- `threads=n` (`n > 0`) builds one scoped `n`-thread Rayon pool at construction. For `detect_concurrent`, that pool bounds **both** frame-level fan-out and intra-frame work, so they cannot oversubscribe each other.

## Build a concurrent detector

```python
import locus

detector = locus.Detector(
    families=[locus.TagFamily.AprilTag36h11],
    threads=4,
    max_concurrent_frames=8,
)

# Equivalent builder form
detector = (
    locus.DetectorBuilder()
    .with_family(locus.TagFamily.AprilTag36h11)
    .with_threads(4)
    .with_max_concurrent_frames(8)
    .build()
)
```

## Detect a batch of frames

```python
frames = [...]  # list of (H, W) uint8 grayscale arrays

results = detector.detect_concurrent(
    frames,
    intrinsics=locus.CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0),
    tag_size=0.166,
)

for i, batch in enumerate(results):
    print(f"frame {i}: {len(batch.ids)} tags")
```

The GIL is released for the entire parallel section, and results come back in the same order as `frames`.

Limitations of `detect_concurrent`:

- `rejected_corners` and `rejected_error_rates` are always empty.
- `debug_telemetry` is not supported; use single-frame `detect(img, debug_telemetry=True)` when debugging.

## One detector per thread (streaming)

When each thread processes its own camera stream, keeping one `Detector` per thread avoids leasing from `detect_concurrent`'s pool:

```python
import threading
import locus

_local = threading.local()


def detect_one(frame):
    if not hasattr(_local, "detector"):
        _local.detector = locus.Detector(families=[locus.TagFamily.AprilTag36h11])
    return _local.detector.detect(frame)
```

## Sizing `max_concurrent_frames`

Start with your core count or your typical batch size, whichever is smaller:

```python
import os
import locus

detector = locus.Detector(max_concurrent_frames=os.cpu_count() or 1)
```

If more frames arrive at once than the pool holds, Locus allocates temporary overflow contexts (~200 KB each) instead of blocking. That handles short bursts well, though sustained oversubscription wastes allocations.
