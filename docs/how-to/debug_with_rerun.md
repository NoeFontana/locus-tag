# Debug with Rerun

Pass `debug_telemetry=True` to `detect()` to capture intermediate pipeline arrays and inspect them in the [Rerun viewer](https://rerun.io).

## Prerequisites

```bash
pip install rerun-sdk
```

From a checkout of this repo, `uv sync --group dev --group bench` installs it too.

## Programmatic debugging

Telemetry is computed only when `debug_telemetry=True` is passed, and copied out of the per-frame arena so the returned arrays remain valid across calls.

```python
import locus
import rerun as rr

rr.init("locus-debug")
rr.spawn()  # or rr.connect_grpc("127.0.0.1:9876") for an existing viewer

detector = locus.Detector()
batch = detector.detect(img, debug_telemetry=True)

if batch.telemetry is not None:
    rr.log("debug/input", rr.Image(img))
    rr.log("debug/threshold", rr.Image(batch.telemetry.threshold_map))
    rr.log("debug/binarized", rr.Image(batch.telemetry.binarized))
```

## Telemetry fields

`batch.telemetry` (`PipelineTelemetry | None`) exposes:

| Field | Shape / dtype | Meaning |
| :--- | :--- | :--- |
| `threshold_map` | `(H, W) uint8` | Adaptive threshold map |
| `binarized` | `(H, W) uint8` | Binarized image fed to segmentation |
| `subpixel_jitter` | `(N, 4, 2) float32 \| None` | Corner shift from initial quad vertices to refined positions |
| `reprojection_errors` | `(N,) float32 \| None` | Per-tag PnP reprojection RMSE (when pose is estimated) |

## Repository CLI visualizer

Inside a clone of this repo, `tools/cli.py visualize` streams a dataset directly into Rerun:

```bash
uv run tools/cli.py visualize --scenario forward --limit 5
```

Pass `--data-dir` to point at a local dataset directory (for example a `render-tag` export):

```bash
uv run tools/cli.py visualize \
    --data-dir /path/to/datasets \
    --scenario my_scenario
```

### Remote viewing

Start the viewer locally with `rerun`, then connect from the remote machine:

```bash
uv run tools/cli.py visualize --rerun-addr <LOCAL_IP>:9876
```

Or serve the web viewer directly from the remote machine:

```bash
uv run tools/cli.py visualize --rerun-serve
```

### Diagnostic layers

- **`pipeline/0_input`**, **`pipeline/1_threshold`**, **`pipeline/2_binarized`** — raw, threshold, and binary images.
- **`pipeline/3_detections`** (green) — accepted, decoded tags.
- **`pipeline/rejected`** (red / orange) — rejected quads (red: failed geometry; orange: passed geometry, failed decode).
- **`pipeline/detections/subpixel_jitter`** (yellow arrows) — shift from initial quad corners to refined positions.
- **`pipeline/repro_err/tag_ID`** — per-tag PnP reprojection RMSE plot.
