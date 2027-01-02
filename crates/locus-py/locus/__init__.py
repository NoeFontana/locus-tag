from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np

from ._config import (
    AdaptivePpbConfig,
    DetectorConfig,
    ProfileName,
    QuadExtractionPolicy,
)
from .locus import (
    AprilGrid,
    BoardEstimateResult,
    CameraIntrinsics,
    CharucoBoard,
    CharucoEstimateResult,
    CharucoTelemetryResult,
    CornerRefinementMode,
    DetectionResult,
    EdLinesImbalanceGatePolicy,
    PipelineTelemetryResult,
    QuadExtractionMode,
    SegmentationConnectivity,
    TagFamily,
    ThresholdMode,
    init_tracy,
)
from .locus import BoardEstimator as _BoardEstimator
from .locus import CharucoRefiner as _CharucoRefiner
from .locus import DistortionModel as _RustDistortionModel
from .locus import (
    PyPose as Pose,
)
from .locus import (
    _create_detector_from_config as _create_detector_from_config,
)

HAS_NON_RECTIFIED = hasattr(_RustDistortionModel, "BrownConrady")
"""True when this wheel was built with the `non_rectified` Cargo feature."""


class LocusFeatureError(RuntimeError):
    """Raised when an operation requires a Cargo feature this wheel was not built with."""


_DISTORTION_REMEDIATION = (
    "Distortion models require the `non_rectified` Cargo feature, which is not "
    "compiled into this wheel. Reinstall from source:\n"
    '    MATURIN_PEP517_ARGS="--features locus-py/non_rectified" \\\n'
    "        pip install --no-binary=locus-tag --force-reinstall locus-tag\n"
    "See the 'Install with distortion support' how-to for details."
)


if HAS_NON_RECTIFIED:
    DistortionModel = _RustDistortionModel  # pyright: ignore[reportAssignmentType]
else:

    class _LeanDistortionModelMeta(type):
        _STRIPPED = ("BrownConrady", "KannalaBrandt")

        def __getattr__(cls, name: str) -> Any:
            if name in cls._STRIPPED:
                raise LocusFeatureError(
                    f"DistortionModel.{name} is unavailable.\n\n{_DISTORTION_REMEDIATION}"
                )
            raise AttributeError(name)

    class DistortionModel(metaclass=_LeanDistortionModelMeta):
        """Lean-build placeholder for the compiled `DistortionModel` enum.

        Exposes only the variants compiled into this wheel. Accessing a variant
        stripped by the lean build (`BrownConrady`, `KannalaBrandt`) raises
        `LocusFeatureError` with a source-install recipe.
        """

        Pinhole = _RustDistortionModel.Pinhole


class BoardEstimator:
    """Stateful estimator for multi-tag board poses (AprilGrid or ChArUco).

    Reuse a single instance across frames to amortize scratch-buffer allocation.
    """

    def __init__(self, board: AprilGrid) -> None:
        """Create an estimator for an [AprilGrid][locus.AprilGrid] board."""
        self._inner = _BoardEstimator(board)

    @classmethod
    def from_charuco(cls, board: CharucoBoard) -> "BoardEstimator":
        """Create an estimator for a [CharucoBoard][locus.CharucoBoard] using marker corners only."""
        instance = cls.__new__(cls)
        instance._inner = _BoardEstimator.from_charuco(board)
        return instance

    def estimate(
        self,
        detector: "Detector",
        img: np.ndarray,
        intrinsics: CameraIntrinsics,
    ) -> BoardEstimateResult:
        """Detect markers in `img` and estimate the 6-DOF board pose.

        Args:
            detector: Configured [Detector][locus.Detector] instance.
            img: Input `(H, W)` grayscale image (`np.uint8`).
            intrinsics: Camera intrinsics for pose estimation.

        Returns:
            A [BoardEstimateResult][locus.BoardEstimateResult] containing tag IDs,
            corners, board pose, and optional 6x6 body-frame pose covariance.
        """
        return self._inner.estimate(detector._inner, img, intrinsics)


class CharucoRefiner:
    """Extracts ChArUco saddle points and estimates board pose.

    Reuse a single instance across frames to amortize scratch-buffer allocation.
    """

    def __init__(self, board: CharucoBoard) -> None:
        """Create a refiner for a [CharucoBoard][locus.CharucoBoard]."""
        self._inner = _CharucoRefiner(board)

    def estimate(
        self,
        detector: "Detector",
        img: np.ndarray,
        intrinsics: CameraIntrinsics,
        debug_telemetry: bool = False,
    ) -> CharucoEstimateResult:
        """Detect ArUco tags, refine checkerboard saddles, and estimate board pose.

        Args:
            detector: Configured [Detector][locus.Detector] instance.
            img: Input `(H, W)` grayscale image (`np.uint8`).
            intrinsics: Camera intrinsics for pose estimation.
            debug_telemetry: If `True`, attach rejected-saddle telemetry.

        Returns:
            A [CharucoEstimateResult][locus.CharucoEstimateResult] containing tag
            detections, refined saddle points, board pose, and optional covariance.
        """
        return self._inner.estimate(detector._inner, img, intrinsics, debug_telemetry)


class FunnelStatus(IntEnum):
    """Status of a candidate in the fast-path decoding funnel.

    Mirrors the Rust `locus_core::batch::FunnelStatus` enum. Values match
    the `uint8` codes stored in
    [DetectionBatch.rejected_funnel_status][locus.DetectionBatch.rejected_funnel_status].
    """

    NoneReason = 0
    """Candidate had not been processed by the funnel."""

    PassedContrast = 1
    """Passed the O(1) contrast gate.

    In `rejected_funnel_status` this means the candidate passed the contrast gate
    but still failed to decode—`crates/locus-core/src/funnel.rs` does not
    overwrite `funnel_status` after the gate runs.
    """

    RejectedContrast = 2
    """Rejected by the O(1) contrast gate (geometry-only failure)."""

    RejectedSampling = 3
    """Reserved for homography-DDA/SIMD-sampling rejection.

    No code path in `locus-core` currently sets this value; decode failures
    appear as `PassedContrast`.
    """


@dataclass(frozen=True)
class DetectionBatch:
    """Vectorized detection results as parallel NumPy arrays."""

    ids: np.ndarray
    """Decoded marker IDs, shape `(N,)`, dtype `int32`."""
    corners: np.ndarray
    """Refined marker corner coordinates, shape `(N, 4, 2)`, dtype `float32`."""
    error_rates: np.ndarray
    """Normalized Hamming error rate per detection, shape `(N,)`, dtype `float32`."""
    poses: np.ndarray | None = None
    """Optional 6-DOF poses `[tx, ty, tz, qw, qx, qy, qz]`, shape `(N, 7)`, dtype `float32`."""
    telemetry: "PipelineTelemetry | None" = None
    """Optional intermediate pipeline artifacts when `debug_telemetry=True`."""
    rejected_corners: np.ndarray | None = None
    """Rejected candidate quad corners, shape `(M, 4, 2)`, dtype `float32`."""
    rejected_error_rates: np.ndarray | None = None
    """Error rates for rejected candidates, shape `(M,)`, dtype `float32`."""
    rejected_funnel_status: np.ndarray | None = None
    """Per-candidate [FunnelStatus][locus.FunnelStatus] codes, shape `(M,)`, dtype `uint8`."""

    @property
    def centers(self) -> np.ndarray:
        """Mean corner positions with shape `(N, 2)`."""
        return np.mean(self.corners, axis=1)

    def __len__(self) -> int:
        return len(self.ids)


@dataclass(frozen=True)
class PipelineTelemetry:
    """Intermediate artifacts captured during detection when `debug_telemetry=True`.

    Pixel arrays are copied out of the Rust arena at result construction time,
    so they remain valid across frames.
    """

    binarized: np.ndarray
    """Binarized image fed to segmentation, shape `(H, W)`, dtype `uint8`."""
    threshold_map: np.ndarray
    """Adaptive threshold map, shape `(H, W)`, dtype `uint8`."""
    subpixel_jitter: np.ndarray | None = None
    """Shift from initial quad corners to refined positions, shape `(N, 4, 2)`, dtype `float32`."""
    reprojection_errors: np.ndarray | None = None
    """Per-tag PnP reprojection RMSE, shape `(N,)`, dtype `float32`."""


class Detector:
    """Fiducial marker detector backed by `locus-core`.

    Initialize with a shipped profile name (`Detector(profile="standard")`), a
    validated [DetectorConfig][locus.DetectorConfig], or no arguments (defaults
    to `"standard"`).

    Orchestration parameters (`decimation`, `threads`, `families`,
    `max_concurrent_frames`) live outside the profile because they describe
    *how* the detector is invoked rather than *what* it detects.
    """

    def __init__(
        self,
        profile: ProfileName | None = None,
        config: DetectorConfig | None = None,
        *,
        decimation: int | None = None,
        threads: int | None = None,
        families: list[TagFamily] | None = None,
        max_concurrent_frames: int | None = None,
    ) -> None:
        """Construct a detector.

        Args:
            profile: Shipped profile name (`"standard"`, `"grid"`, or `"high_accuracy"`).
                Mutually exclusive with `config`.
            config: Validated [DetectorConfig][locus.DetectorConfig]. Mutually exclusive
                with `profile`.
            decimation: Optional spatial decimation factor before segmentation.
            threads: Rayon worker count. `0` or `None` uses the global Rayon pool
                (`RAYON_NUM_THREADS` / core count); `n > 0` builds one scoped
                `n`-thread pool covering both `detect` and `detect_concurrent`.
            families: Tag families to decode. Defaults to `[TagFamily.AprilTag36h11]`.
            max_concurrent_frames: Frame-context pool size leased by
                [detect_concurrent][locus.Detector.detect_concurrent] (default `1`).

        Raises:
            ValueError: If both `profile` and `config` are provided.
        """
        if profile is not None and config is not None:
            raise ValueError("Pass either `profile` or `config`, not both.")

        if config is None:
            config = DetectorConfig.from_profile(profile or "standard")

        if families is None:
            families = [TagFamily.AprilTag36h11]

        self._inner = _create_detector_from_config(
            config_json=config.model_dump_json(),
            decimation=decimation,
            threads=threads,
            families=[int(f) for f in families],
            max_concurrent_frames=max_concurrent_frames,
        )

    def config(self) -> DetectorConfig:
        """Return the active detector configuration as a nested model.

        Rust serializes its live config into the profile-JSON format and Python
        re-parses it, so the readback includes every field without drift.
        """
        return DetectorConfig.model_validate_json(self._inner.config())

    def set_families(self, families: list[TagFamily]):
        """Update the tag families to detect."""
        family_values = [int(f) for f in families]
        self._inner.set_families(family_values)

    def detect(
        self,
        img: np.ndarray,
        intrinsics: CameraIntrinsics | None = None,
        tag_size: float | None = None,
        debug_telemetry: bool = False,
        **kwargs,
    ) -> DetectionBatch:
        """Detect tags in a single grayscale image.

        Args:
            img: Input `(H, W)` grayscale image (`np.uint8`).
            intrinsics: Optional [CameraIntrinsics][locus.CameraIntrinsics] for 3D pose estimation.
            tag_size: Optional physical tag side length in meters.
            debug_telemetry: If `True`, attach intermediate pipeline artifacts to
                `batch.telemetry`.

        Returns:
            A vectorized [DetectionBatch][locus.DetectionBatch].
        """
        if img.dtype != np.uint8:
            raise ValueError(f"Input image must be uint8, got {img.dtype}")

        raw = self._inner.detect(
            img,
            intrinsics=intrinsics,
            tag_size=tag_size,
            debug_telemetry=debug_telemetry,
            **kwargs,
        )

        telemetry = None
        if raw.telemetry is not None:
            t = raw.telemetry
            telemetry = PipelineTelemetry(
                binarized=t.binarized,
                threshold_map=t.threshold_map,
                subpixel_jitter=t.subpixel_jitter,
                reprojection_errors=t.reprojection_errors,
            )

        return DetectionBatch(
            ids=raw.ids,
            corners=raw.corners,
            error_rates=raw.error_rates,
            poses=raw.poses,
            rejected_corners=raw.rejected_corners,
            rejected_error_rates=raw.rejected_error_rates,
            rejected_funnel_status=raw.rejected_funnel_status,
            telemetry=telemetry,
        )

    def detect_concurrent(
        self,
        frames: list[np.ndarray],
        intrinsics: CameraIntrinsics | None = None,
        tag_size: float | None = None,
    ) -> list[DetectionBatch]:
        """Detect tags in multiple frames concurrently via Rayon.

        Releases the GIL for the entire parallel section. Telemetry and
        rejected-corner data are not available via this method.

        Args:
            frames: List of `(H, W)` grayscale `np.uint8` images.
            intrinsics: Optional [CameraIntrinsics][locus.CameraIntrinsics] for 3D pose estimation.
            tag_size: Optional physical tag side length in meters.

        Returns:
            A list of [DetectionBatch][locus.DetectionBatch], one per input frame,
            in the same order.
        """
        for i, img in enumerate(frames):
            if img.dtype != np.uint8:
                raise ValueError(f"Frame {i} must be uint8, got {img.dtype}")

        raw_results = self._inner.detect_concurrent(
            frames,
            intrinsics=intrinsics,
            tag_size=tag_size,
        )

        return [
            DetectionBatch(
                ids=r.ids,
                corners=r.corners,
                error_rates=r.error_rates,
                poses=r.poses,
                rejected_corners=r.rejected_corners,
                rejected_error_rates=r.rejected_error_rates,
                rejected_funnel_status=r.rejected_funnel_status,
            )
            for r in raw_results
        ]


class DetectorBuilder:
    """Fluent builder for [Detector][locus.Detector].

    Configures orchestration options alongside a profile or
    [DetectorConfig][locus.DetectorConfig]:

    ```python
    cfg = locus.DetectorConfig.from_profile("standard")
    cfg.quad.min_area = 400
    detector = (
        locus.DetectorBuilder()
        .with_config(cfg)
        .with_family(locus.TagFamily.AprilTag36h11)
        .with_max_concurrent_frames(8)
        .build()
    )
    ```

    [build][locus.DetectorBuilder.build] re-validates the configuration through
    Pydantic, so post-construction edits are checked before Rust builds the detector.
    """

    def __init__(self) -> None:
        self._config: DetectorConfig | None = None
        self._families: list[TagFamily] = []
        self._decimation: int | None = None
        self._threads: int | None = None
        self._max_concurrent_frames: int | None = None

    def with_profile(self, profile: ProfileName) -> "DetectorBuilder":
        """Use a shipped profile (`"standard"`, `"grid"`, or `"high_accuracy"`)."""
        self._config = DetectorConfig.from_profile(profile)
        return self

    def with_config(self, config: DetectorConfig) -> "DetectorBuilder":
        """Use a [DetectorConfig][locus.DetectorConfig] (defaults to `"standard"`)."""
        self._config = config
        return self

    def with_family(self, family: TagFamily) -> "DetectorBuilder":
        """Add a tag family to decode (defaults to `AprilTag36h11` when none is added)."""
        if family not in self._families:
            self._families.append(family)
        return self

    def with_decimation(self, decimation: int) -> "DetectorBuilder":
        """Decimate the input by this factor before segmentation."""
        self._decimation = decimation
        return self

    def with_threads(self, threads: int) -> "DetectorBuilder":
        """Rayon pool worker count; `0` uses the global pool."""
        self._threads = threads
        return self

    def with_max_concurrent_frames(self, n: int) -> "DetectorBuilder":
        """Size of the frame-context pool used by [Detector.detect_concurrent][locus.Detector.detect_concurrent]."""
        self._max_concurrent_frames = n
        return self

    def build(self) -> Detector:
        """Validate the configuration and construct a [Detector][locus.Detector]."""
        config = self._config or DetectorConfig.from_profile("standard")
        config = DetectorConfig.model_validate_json(config.model_dump_json())
        return Detector(
            config=config,
            decimation=self._decimation,
            threads=self._threads,
            families=list(self._families) or None,
            max_concurrent_frames=self._max_concurrent_frames,
        )


__all__ = [
    "HAS_NON_RECTIFIED",
    "AdaptivePpbConfig",
    "AprilGrid",
    "BoardEstimateResult",
    "BoardEstimator",
    "CameraIntrinsics",
    "CharucoBoard",
    "CharucoEstimateResult",
    "CharucoRefiner",
    "CharucoTelemetryResult",
    "CornerRefinementMode",
    "DetectionBatch",
    "DetectionResult",
    "Detector",
    "DetectorBuilder",
    "DetectorConfig",
    "DistortionModel",
    "EdLinesImbalanceGatePolicy",
    "FunnelStatus",
    "LocusFeatureError",
    "PipelineTelemetryResult",
    "Pose",
    "QuadExtractionMode",
    "QuadExtractionPolicy",
    "SegmentationConnectivity",
    "TagFamily",
    "ThresholdMode",
    "init_tracy",
]
