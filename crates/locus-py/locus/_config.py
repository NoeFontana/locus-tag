"""Nested DetectorConfig schema and JSON profile loader.

The JSON profiles shipped inside `locus-core`
(`crates/locus-core/profiles/*.json`) are the authoritative detector
configuration; this module is the Python reader and writer of that format.
The schema mirrors the profiles' grouping; Rust deserializes the same files
(via `include_str!`) into its flat `DetectorConfig`, and Python reads the
exact embedded bytes through the `_shipped_profile_json` FFI hook. The field
defaults equal Rust's `DetectorConfig::default()` (the `standard` profile),
so a key omitted from a custom profile takes the same value on both sides.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeAlias, TypeVar, cast

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    WithJsonSchema,
    model_validator,
)

from .locus import (
    CornerRefinementMode,
    EdLinesImbalanceGatePolicy,
    QuadExtractionMode,
    SegmentationConnectivity,
    ThresholdMode,
    _shipped_profile_json,
)

_E = TypeVar("_E")

ProfileName: TypeAlias = Literal[
    "standard",
    "grid",
    "high_accuracy",
]
SHIPPED_PROFILES: tuple[ProfileName, ...] = (
    "standard",
    "grid",
    "high_accuracy",
)
_ADAPTIVE_PROFILES: frozenset[ProfileName] = frozenset({"high_accuracy"})
_STATIC_ONLY_PROFILES: frozenset[ProfileName] = frozenset(SHIPPED_PROFILES) - _ADAPTIVE_PROFILES


def _enum_registry(enum_cls: type[_E]) -> tuple[dict[int, _E], dict[str, _E], dict[_E, str]]:
    # PyO3 int-enums are not `enum.IntEnum`, so walk class attributes to build
    # a constructible lookup. Called 3x per enum at import time (once each from
    # `_coerce`, `_serialize_name`, `_enum_field`) — cheap enough that caching
    # is not worth the typeshed friction around `functools.cache`.
    by_int: dict[int, _E] = {}
    by_name: dict[str, _E] = {}
    to_name: dict[_E, str] = {}
    for attr in dir(enum_cls):
        if attr.startswith("_"):
            continue
        variant = getattr(enum_cls, attr)
        if isinstance(variant, enum_cls):
            by_int[int(cast(Any, variant))] = variant
            by_name[attr] = variant
            to_name[variant] = attr
    return by_int, by_name, to_name


def _coerce(enum_cls: type[_E]):
    by_int, by_name, _ = _enum_registry(enum_cls)

    def _inner(value: Any) -> _E:
        if isinstance(value, enum_cls):
            return value
        # `bool` is an `int` subclass; a boolean is never a valid variant.
        if isinstance(value, bool):
            raise ValueError(
                f"{enum_cls.__name__}: boolean {value!r} is not a valid variant "
                f"(allowed names: {sorted(by_name)})"
            )
        if isinstance(value, str):
            try:
                return by_name[value]
            except KeyError as exc:
                raise ValueError(
                    f"{enum_cls.__name__}: {value!r} is not a valid variant name "
                    f"(allowed: {sorted(by_name)})"
                ) from exc
        try:
            return by_int[int(value)]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"{enum_cls.__name__}: value {value!r} is not a valid variant "
                f"(allowed ints: {sorted(by_int)}; allowed names: {sorted(by_name)})"
            ) from exc

    return _inner


def _serialize_name(enum_cls: type[_E]):
    _, _, to_name = _enum_registry(enum_cls)

    def _inner(value: _E) -> str:
        try:
            return to_name[value]
        except KeyError as exc:
            raise ValueError(f"Unknown {enum_cls.__name__} variant: {value!r}") from exc

    return _inner


def _enum_field(enum_cls: type[_E]) -> Any:
    # String-in JSON, enum-instance in Python.
    _, by_name, _ = _enum_registry(enum_cls)
    return Annotated[
        enum_cls,
        BeforeValidator(_coerce(enum_cls)),
        PlainSerializer(_serialize_name(enum_cls), when_used="json", return_type=str),
        WithJsonSchema({"type": "string", "enum": sorted(by_name)}),
    ]


if TYPE_CHECKING:
    # The static type checker needs plain type aliases to accept these in field annotations.
    # At runtime the `else` branch installs the `Annotated[...]` wrapper so
    # Pydantic sees the validators/serializers; the two views describe the
    # same values — see `_enum_field` for the runtime metadata shape.
    _CornerRefinementField: TypeAlias = CornerRefinementMode
    _QuadExtractionField: TypeAlias = QuadExtractionMode
    _SegConnField: TypeAlias = SegmentationConnectivity
    _ImbalanceGateField: TypeAlias = EdLinesImbalanceGatePolicy
    _ThresholdModeField: TypeAlias = ThresholdMode
else:
    _CornerRefinementField = _enum_field(CornerRefinementMode)
    _QuadExtractionField = _enum_field(QuadExtractionMode)
    _SegConnField = _enum_field(SegmentationConnectivity)
    _ImbalanceGateField = _enum_field(EdLinesImbalanceGatePolicy)
    _ThresholdModeField = _enum_field(ThresholdMode)


class ThresholdConfig(BaseModel):
    """Adaptive thresholding and sharpening settings."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    tile_size: int = Field(default=8, ge=2, le=64)
    """Tile size in pixels for `TileMidExtreme` thresholding."""
    enable_sharpening: bool = True
    """Apply image sharpening prior to thresholding."""
    mode: _ThresholdModeField = Field(default_factory=lambda: ThresholdMode.TileMidExtreme)
    """Foreground thresholding mode.

    `TileMidExtreme` is used by every shipped profile; `LocalMean` is opt-in
    and changes detector output on every frame.
    """
    local_mean_radius: int = Field(default=7, ge=1, le=127)
    """Window radius (px) for the `LocalMean` thresholder."""
    noise_k: float = Field(default=4.0, gt=0.0, allow_inf_nan=False)
    """Noise-calibrated offset `k` for `LocalMean` thresholding.

    Subtracts `clamp(round(k * sigma_n), 2, 20)` gray levels from the local
    mean, where `sigma_n` is the estimated frame sensor noise.
    """


class AdaptivePpbConfig(BaseModel):
    """Per-candidate extraction routing based on pixels-per-bit (PPB).

    Candidates with `ppb < threshold` run `low_extraction` + `low_refinement`;
    candidates with `ppb >= threshold` run `high_extraction` + `high_refinement`.
    At `ppb == threshold` exactly the low route wins (deterministic tie-break
    for snapshot stability).
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    threshold: float = Field(default=2.5, gt=1.0, lt=5.0)
    low_extraction: _QuadExtractionField = Field(
        default_factory=lambda: QuadExtractionMode.ContourRdp
    )
    high_extraction: _QuadExtractionField = Field(
        default_factory=lambda: QuadExtractionMode.EdLines
    )
    low_refinement: _CornerRefinementField = Field(default_factory=lambda: CornerRefinementMode.Erf)
    # Python reserves the bare keyword `None`, but PyO3 exposes the enum
    # variant by its Rust name, so we reach it through `getattr`.
    high_refinement: _CornerRefinementField = Field(
        default_factory=lambda: getattr(CornerRefinementMode, "None")
    )


class _AdaptivePpbPolicy(BaseModel):
    """Wrapper mirroring serde's externally-tagged `{"AdaptivePpb": {...}}` form."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    AdaptivePpb: AdaptivePpbConfig


# Serde's default externally-tagged enum format yields either the unit string
# "Static" or a wrapped object `{"AdaptivePpb": {...}}`. Pydantic accepts both
# via this union; Rust's `QuadExtractionPolicy` deserializes the same shapes.
QuadExtractionPolicy: TypeAlias = Literal["Static"] | _AdaptivePpbPolicy


class QuadConfig(BaseModel):
    """Candidate quad extraction and geometric filtering settings."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    min_area: int = Field(default=36, ge=1)
    max_aspect_ratio: float = Field(default=10.0, ge=1.0)
    min_fill_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    max_fill_ratio: float = Field(default=0.98, ge=0.0, le=1.0)
    min_edge_length: float = Field(default=4.0, gt=0.0)
    min_edge_score: float = Field(default=4.0, ge=0.0)
    subpixel_refinement_sigma: float = Field(default=0.6, ge=0.0)
    upscale_factor: int = Field(default=1, ge=1)
    max_elongation: float = Field(default=0.0, ge=0.0)
    min_density: float = Field(default=0.0, ge=0.0, le=1.0)
    split_fused: bool = False
    """Split components that failed to decode at necks opened by a 2x2 erosion.

    Helps separate markers joined at corners by ink spread or blur (such as
    Kalibr AprilGrid connectors). Off by default due to cost on textured
    backgrounds; `grid` enables it. Inert under a declared lens model and
    whenever `extraction_policy` may route to `EdLines`.
    """
    extraction_mode: _QuadExtractionField = Field(
        default_factory=lambda: QuadExtractionMode.ContourRdp
    )
    edlines_imbalance_gate: _ImbalanceGateField = Field(
        default_factory=lambda: EdLinesImbalanceGatePolicy.Disabled
    )
    extraction_policy: QuadExtractionPolicy = "Static"
    """Quad extraction routing policy.

    `"Static"` runs `extraction_mode` + `decoder.refinement_mode` on every
    candidate. `{"AdaptivePpb": {...}}` routes each candidate by pixels-per-bit
    and requires `decoder.refinement_mode="None"`.
    """

    @model_validator(mode="after")
    def _check_fill_ratio_ordering(self) -> QuadConfig:
        if self.min_fill_ratio >= self.max_fill_ratio:
            raise ValueError(
                f"quad.min_fill_ratio ({self.min_fill_ratio}) must be strictly less than "
                f"max_fill_ratio ({self.max_fill_ratio})"
            )
        return self


class DecoderConfig(BaseModel):
    """Decoding, border verification, and corner refinement settings."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    min_contrast: float = Field(default=20.0, ge=0.0)
    refinement_mode: _CornerRefinementField = Field(
        default_factory=lambda: CornerRefinementMode.Erf
    )
    max_hamming_error: int | None = Field(default=None, ge=0)
    """Maximum Hamming errors accepted during decoding.

    `None` (default) defers to each registered family's tightest safe budget
    (`16h5 = 0`, `4x4_* = 1`, `36h11 = 2`, `6x6_250 = 2`). An explicit integer
    overrides every family uniformly.
    """
    max_border_error_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    """Largest fraction of the black border ring that may read bright.

    `None` (default) uses each family's codeword error density
    (`max_hamming_error / bit_count`). `1.0` disables the check (as in
    `high_accuracy`).
    """
    corner_subpix: bool = True
    """Run the post-decode sub-pixel corner stage on undistorted cameras.

    Fuses gradient-orthogonality junctions with whole-edge line intersections,
    repairs misplaced seed corners, and calibrates out photometric inset using
    the marker's own bit edges. Skips markers with a border under ~3.3 px wide.
    """
    marker_border_bits: int = Field(default=1, ge=1, le=3)
    """Width of the printed black border in bits (OpenCV's `markerBorderBits`).

    Set to `2` for Kalibr's AprilGrid so payloads are sampled on their true
    lattice and border verification and corner windows match the print width.
    """


class PoseConfig(BaseModel):
    """6-DOF pose refinement and outlier-rejection settings."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    huber_delta_px: float = Field(default=1.5, ge=0.0)
    tikhonov_alpha_max: float = Field(default=0.25, ge=0.0)
    sigma_n_sq: float = Field(default=4.0, ge=0.0)
    structure_tensor_radius: int = Field(default=2, ge=1, le=8)
    pose_consistency_fpr: float = Field(default=0.0, ge=0.0, lt=1.0)
    """Target false-positive rate for the reprojection-consistency gate.

    `0.0` (default) disables the gate. Positive values derive a chi-squared
    critical threshold; rejected poses are surfaced as `None`. Values `>= 1.0`
    are rejected.
    """
    pose_consistency_gate_sigma_px: float = Field(default=1.0, gt=0.0)
    """Pixel sigma assumed by the chi-squared consistency gate's null distribution.

    Independent of `sigma_n_sq` so calibration stays valid when LM uses
    anisotropic structure-tensor weights.
    """
    outlier_drop_d2_threshold: float = Field(default=0.0, ge=0.0)
    """Outlier-aware corner-drop trigger threshold (squared Mahalanobis).

    After weighted LM converges, if one corner's `d²` exceeds this threshold
    and dominates the second-worst corner by at least 2x, that corner is masked
    and LM re-runs warm-started. The 3-corner pose is kept only if its
    aggregate `d²` over the three kept corners strictly improves. `0.0`
    disables the check; `25.0` (~5 sigma) is recommended and enabled by
    `high_accuracy`.
    """
    pose_edge_refinement_enabled: bool = Field(default=False)
    """Enable model-edge pose refinement against internal bit-grid edges.

    Reduces rotation tail error while re-anchoring translation to the corners.
    Requires camera intrinsics and `tag_size`. Disabled by default.
    """


class SegmentationConfig(BaseModel):
    """Connected-component segmentation settings."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    connectivity: _SegConnField = Field(default_factory=lambda: SegmentationConnectivity.Four)


class DetectorConfig(BaseModel):
    """Nested detector configuration.

    The three shipped profiles live in `crates/locus-core/profiles/*.json` and
    are embedded into the Rust crate at compile time; Python reads the same
    bytes through FFI. Load via [from_profile][locus.DetectorConfig.from_profile]
    or [from_profile_json][locus.DetectorConfig.from_profile_json].
    """

    model_config = ConfigDict(extra="forbid", frozen=False, arbitrary_types_allowed=True)

    name: str | None = None
    threshold: ThresholdConfig = Field(default_factory=ThresholdConfig)
    quad: QuadConfig = Field(default_factory=QuadConfig)
    decoder: DecoderConfig = Field(default_factory=DecoderConfig)
    pose: PoseConfig = Field(default_factory=PoseConfig)
    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)

    @model_validator(mode="after")
    def _check_cross_group_compat(self) -> DetectorConfig:
        if (
            self.quad.extraction_mode == QuadExtractionMode.EdLines
            and self.decoder.refinement_mode == CornerRefinementMode.Erf
        ):
            raise ValueError(
                "quad.extraction_mode=EdLines is incompatible with decoder.refinement_mode=Erf"
            )
        # Mirrors `DetectorConfig::validate` in `crates/locus-core/src/config.rs`.
        if isinstance(self.quad.extraction_policy, _AdaptivePpbPolicy):
            if self.decoder.refinement_mode != getattr(CornerRefinementMode, "None"):
                raise ValueError(
                    "quad.extraction_policy=AdaptivePpb requires decoder.refinement_mode=None; "
                    "the AdaptivePpb routes carry their own refinement modes"
                )
            p = self.quad.extraction_policy.AdaptivePpb
            if p.low_extraction == p.high_extraction:
                raise ValueError(
                    "quad.extraction_policy.AdaptivePpb has identical low/high extraction "
                    'modes; use "Static" for single-mode operation'
                )
            # `threshold` bounds are already enforced by the Pydantic Field
            # constraints (gt=1.0, lt=5.0) on AdaptivePpbConfig; re-checking
            # here would duplicate the message surface.
            for ext, refine in (
                (p.low_extraction, p.low_refinement),
                (p.high_extraction, p.high_refinement),
            ):
                if ext == QuadExtractionMode.EdLines and refine == CornerRefinementMode.Erf:
                    raise ValueError(
                        "quad.extraction_policy.AdaptivePpb route uses EdLines with "
                        "refinement_mode=Erf, which is incompatible"
                    )
        return self

    @classmethod
    def from_profile(cls, name: ProfileName) -> DetectorConfig:
        """Load a shipped profile by name.

        General-purpose profiles stay on `QuadExtractionPolicy::Static`;
        adaptive routing lives in opt-in profiles (currently `high_accuracy`).
        """
        if name not in SHIPPED_PROFILES:
            raise ValueError(
                f"Unknown shipped profile {name!r}; expected one of {sorted(SHIPPED_PROFILES)}"
            )
        cfg = cls.model_validate_json(_shipped_profile_json(name))
        if name in _STATIC_ONLY_PROFILES and cfg.quad.extraction_policy != "Static":
            raise ValueError(
                f'Shipped profile {name!r} must carry quad.extraction_policy="Static"; '
                "adaptive routing lives in opt-in profiles only"
            )
        return cfg

    @classmethod
    def from_profile_json(cls, json_str: str) -> DetectorConfig:
        """Load a user-supplied profile from a JSON string."""
        return cls.model_validate_json(json_str)


__all__ = [
    "SHIPPED_PROFILES",
    "AdaptivePpbConfig",
    "DecoderConfig",
    "DetectorConfig",
    "PoseConfig",
    "ProfileName",
    "QuadConfig",
    "QuadExtractionPolicy",
    "SegmentationConfig",
    "ThresholdConfig",
]
