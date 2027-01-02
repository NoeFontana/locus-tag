# Python API reference

Locus exposes two public API surfaces, each documented by its native tool:

- **Python (`locus`)** — documented across the pages below, generated from the package docstrings and type stubs.
- **Rust (`locus-core`)** — documented by rustdoc on [docs.rs/locus-core](https://docs.rs/locus-core).

| Page | Contents |
| :--- | :--- |
| [Detector](detector.md) | `Detector`, `DetectorBuilder`, `init_tracy`, and thread control |
| [Configuration](config.md) | `DetectorConfig`, nested config groups, and `AdaptivePpbConfig` |
| [Results & Telemetry](results.md) | `DetectionBatch`, `PipelineTelemetry`, `Pose`, and `FunnelStatus` |
| [Boards](boards.md) | `AprilGrid`, `CharucoBoard`, `BoardEstimator`, `CharucoRefiner`, and result types |
| [Camera & Enums](geometry.md) | `CameraIntrinsics`, `DistortionModel`, feature flag/error, and configuration enums |
