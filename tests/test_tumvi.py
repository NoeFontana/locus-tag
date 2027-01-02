"""TUM-VI calib-cam1 dataset regression tests (Python API).

Exercises detection of AprilTag 36h11 markers (2-bit Kalibr AprilGrid border)
on real 16-bit grayscale fisheye frames from the TUM-VI calibration sequence
(512×512, 195° Kannala–Brandt lens).

Requirements:
  - TUM-VI calib-cam1 dataset: ``cargo xtask data fetch tumvi``
  - Env var ``LOCUS_TUMVI_DATASET_DIR`` or auto-discovered ``tests/data/tumvi``
"""

import os
from pathlib import Path

import numpy as np
import pytest

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # noqa: N806

# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------

_TUMVI_ENV = os.environ.get("LOCUS_TUMVI_DATASET_DIR", "")
_DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "tests" / "data" / "tumvi"
TUMVI_ROOT = Path(_TUMVI_ENV) if _TUMVI_ENV else _DEFAULT_ROOT
CAM0_DIR = TUMVI_ROOT / "dataset-calib-cam1_512_16" / "mav0" / "cam0" / "data"

_DATASET_AVAILABLE = CAM0_DIR.is_dir()
_PILLOW_AVAILABLE = Image is not None

pytestmark = [
    pytest.mark.skipif(not _DATASET_AVAILABLE, reason="TUM-VI dataset not available"),
    pytest.mark.skipif(not _PILLOW_AVAILABLE, reason="Pillow not installed"),
]

# ---------------------------------------------------------------------------
# Constants (TUM-VI calib-cam1 AprilGrid — 6×6 tag36h11, 2-bit border)
# ---------------------------------------------------------------------------

TUMVI_GRID_TAGS = 36  # 6×6 grid, IDs 0–35
SAMPLE_STRIDE = 10


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_images() -> list[Path]:
    """Return sorted list of cam0 PNG paths."""
    return sorted(CAM0_DIR.glob("*.png"))


def _read_u8(path: Path) -> np.ndarray:
    """Read a TUM-VI PNG (16-bit grayscale) as a contiguous uint8 image."""
    arr = np.asarray(Image.open(path))  # type: ignore[union-attr]
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.dtype == np.uint16:
        arr = (arr >> 8).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return np.ascontiguousarray(arr)


def _make_detector():
    import locus  # noqa: PLC0415 — deferred import so skip works without wheel

    cfg = locus.DetectorConfig.from_profile("grid")
    cfg.decoder.marker_border_bits = 2
    return locus.Detector(config=cfg, families=[locus.TagFamily.AprilTag36h11])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_tumvi_detection_recall() -> None:
    """At least 50 % of sampled frames should detect ≥ 20 of the 36 grid tags."""
    detector = _make_detector()
    images = _load_images()
    sampled = images[::SAMPLE_STRIDE]
    assert len(sampled) > 0, "No images found in cam0/data/"

    good_frames = 0
    for img_path in sampled:
        img = _read_u8(img_path)
        results = detector.detect(img)
        if len(results.ids) >= 20:
            good_frames += 1

    recall = good_frames / len(sampled)
    assert recall >= 0.5, (
        f"Detection recall too low: {recall:.2%} "
        f"({good_frames}/{len(sampled)} frames with ≥20 tags)"
    )


def test_tumvi_no_false_positives() -> None:
    """Verify that detected tag IDs fall within the expected 0–35 range."""
    detector = _make_detector()
    images = _load_images()
    sampled = images[::SAMPLE_STRIDE]

    for img_path in sampled:
        img = _read_u8(img_path)
        results = detector.detect(img)
        for tag_id in results.ids:
            assert 0 <= tag_id < TUMVI_GRID_TAGS, (
                f"{img_path.name}: unexpected tag ID {tag_id} (expected 0–35)"
            )
