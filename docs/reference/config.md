# Configuration

Detection settings are Pydantic-validated models matching the JSON profiles shipped in `crates/locus-core/profiles/*.json`. Start from a shipped profile (`"standard"`, `"grid"`, or `"high_accuracy"`), edit the nested group you need, and pass the result to `Detector(config=...)`.

```python
import locus

cfg = locus.DetectorConfig.from_profile("standard")
cfg.threshold.tile_size = 16
cfg.decoder.min_contrast = 10.0

detector = locus.Detector(config=cfg)
```

::: locus.DetectorConfig

::: locus._config.ThresholdConfig

::: locus._config.QuadConfig

::: locus._config.DecoderConfig

::: locus._config.PoseConfig

::: locus._config.SegmentationConfig

::: locus.AdaptivePpbConfig
