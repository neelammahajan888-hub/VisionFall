"""VisionFall - Phase 2 tests: camera configuration and ROI validation.

These tests are pure Python - no webcam, no OpenCV, no GUI required.

Run:  pytest tests/ -v   (from the visionfall folder, venv active)
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from visionfall.camera_config import (
    CameraConfig,
    ConfigError,
    ConfigNotFoundError,
    ConfigValidationError,
    build_config,
    load_config,
    save_config,
    validate_roi,
)

FRAME_W, FRAME_H = 640, 480


def _make_config(**overrides) -> CameraConfig:
    base = dict(
        camera_index=0,
        camera_backend="dshow",
        frame_width=FRAME_W,
        frame_height=FRAME_H,
        roi_x=160,
        roi_y=60,
        roi_width=320,
        roi_height=400,
        calibrated_at="2026-10-31T12:00:00+00:00",
        config_version="1.0",
    )
    base.update(overrides)
    return CameraConfig(**base)


# ----------------------------------------------------------------------
# ROI validation
# ----------------------------------------------------------------------
def test_valid_roi():
    assert validate_roi((160, 60, 320, 400), FRAME_W, FRAME_H) == (160, 60, 320, 400)


def test_invalid_roi_zero_width():
    with pytest.raises(ConfigValidationError):
        validate_roi((160, 60, 0, 400), FRAME_W, FRAME_H)


def test_invalid_roi_zero_height():
    with pytest.raises(ConfigValidationError):
        validate_roi((160, 60, 320, 0), FRAME_W, FRAME_H)


def test_roi_outside_frame_boundaries():
    # extends past the right edge
    with pytest.raises(ConfigValidationError, match="outside"):
        validate_roi((500, 60, 200, 400), FRAME_W, FRAME_H)
    # extends past the bottom edge
    with pytest.raises(ConfigValidationError, match="outside"):
        validate_roi((160, 400, 100, 200), FRAME_W, FRAME_H)
    # negative origin
    with pytest.raises(ConfigValidationError):
        validate_roi((-10, 60, 100, 100), FRAME_W, FRAME_H)


def test_roi_excessively_small():
    with pytest.raises(ConfigValidationError, match="too small"):
        validate_roi((160, 60, 20, 20), FRAME_W, FRAME_H)


# ----------------------------------------------------------------------
# Configuration save / load round-trip
# ----------------------------------------------------------------------
def test_config_save_and_load_roundtrip(tmp_path: Path):
    cfg = _make_config()
    dest = tmp_path / "config" / "camera_config.json"

    save_config(cfg, dest)

    assert dest.is_file()
    loaded = load_config(dest)
    assert loaded == cfg                       # dataclass equality
    # must be valid JSON on disk
    data = json.loads(dest.read_text(encoding="utf-8"))
    assert data["roi_width"] == 320
    assert data["config_version"] == "1.0"


def test_save_does_not_corrupt_existing_config(tmp_path: Path):
    """Atomic saving: a failed save must leave the old file intact."""
    dest = tmp_path / "camera_config.json"
    good = _make_config()
    save_config(good, dest)
    original_bytes = dest.read_bytes()

    # A config with invalid ROI fails validation BEFORE any file is written
    bad = _make_config(roi_width=0)
    with pytest.raises(ConfigValidationError):
        save_config(bad, dest)

    assert dest.read_bytes() == original_bytes


# ----------------------------------------------------------------------
# Missing / malformed configuration
# ----------------------------------------------------------------------
def test_missing_configuration_file(tmp_path: Path):
    with pytest.raises(ConfigNotFoundError):
        load_config(tmp_path / "does_not_exist.json")


def test_malformed_json(tmp_path: Path):
    dest = tmp_path / "broken.json"
    dest.write_text("{ this is not json", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="not valid JSON"):
        load_config(dest)


def test_json_missing_keys(tmp_path: Path):
    dest = tmp_path / "partial.json"
    dest.write_text(json.dumps({"camera_index": 0}), encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="missing keys"):
        load_config(dest)


# ----------------------------------------------------------------------
# Frame-dimension and structural validation
# ----------------------------------------------------------------------
def test_invalid_frame_dimensions():
    with pytest.raises(ConfigValidationError):
        _make_config(frame_width=0).validate()
    with pytest.raises(ConfigValidationError):
        _make_config(frame_height=-480).validate()


def test_config_with_roi_outside_frame_rejected():
    with pytest.raises(ConfigValidationError, match="outside"):
        _make_config(roi_x=600, roi_width=100).validate()


def test_config_rejects_wrong_types(tmp_path: Path):
    dest = tmp_path / "types.json"
    payload = _make_config().to_dict()
    payload["camera_index"] = "0"          # string instead of int
    dest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="integers"):
        load_config(dest)


def test_build_config_validates_before_returning():
    with pytest.raises(ConfigValidationError):
        build_config(0, "dshow", FRAME_W, FRAME_H, (600, 60, 100, 100))


def test_all_errors_share_configerror_base():
    """Callers can catch one exception family."""
    for exc_type in (ConfigNotFoundError, ConfigValidationError):
        assert issubclass(exc_type, ConfigError)
    assert issubclass(ConfigError, Exception)
