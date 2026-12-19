"""VisionFall - camera configuration persistence and validation (Phase 2).

This module is deliberately PURE PYTHON (json, pathlib, os, tempfile).
It must never import cv2 or mediapipe, so every function here can be unit
tested on machines without a webcam, without OpenCV, and without a GUI.

Design notes
------------
* Atomic saving: the config is written to a temporary file in the SAME
  directory and then moved into place with os.replace(). If the process dies
  mid-write, the previous good configuration is never corrupted.
* Validation never "fixes" data silently and never swallows exceptions:
  problems raise typed errors (ConfigError subclasses) with human-readable
  messages. Callers decide what to do.
* A missing file raises ConfigNotFoundError (a ConfigError subclass) rather
  than a bare FileNotFoundError, so callers can catch one family.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Bump when the configuration schema changes in a future phase.
CONFIG_VERSION = "1.0"

# A monitoring ROI smaller than this is unusable for pose analysis.
MIN_ROI_SIDE_PX = 40


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------
class ConfigError(Exception):
    """Base class for all camera-configuration problems."""


class ConfigNotFoundError(ConfigError):
    """The configuration file does not exist."""


class ConfigValidationError(ConfigError):
    """The configuration file exists but is malformed or semantically invalid."""


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------
@dataclass
class CameraConfig:
    """Everything VisionFall needs to reopen the camera and the monitored area."""

    camera_index: int
    camera_backend: str          # "auto" | "dshow" | "msmf" | ...
    frame_width: int
    frame_height: int
    roi_x: int
    roi_y: int
    roi_width: int
    roi_height: int
    calibrated_at: str           # ISO-8601 UTC timestamp
    config_version: str = CONFIG_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CameraConfig":
        """Build from a dict, raising ConfigValidationError on any problem."""
        if not isinstance(data, dict):
            raise ConfigValidationError("configuration must be a JSON object")

        required = (
            "camera_index", "camera_backend", "frame_width", "frame_height",
            "roi_x", "roi_y", "roi_width", "roi_height",
            "calibrated_at", "config_version",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise ConfigValidationError(f"missing keys: {', '.join(missing)}")

        int_fields = (
            "camera_index", "frame_width", "frame_height",
            "roi_x", "roi_y", "roi_width", "roi_height",
        )
        bad_types = [k for k in int_fields
                     if not isinstance(data[k], int) or isinstance(data[k], bool)]
        if bad_types:
            raise ConfigValidationError(
                f"fields must be integers: {', '.join(bad_types)}")

        for k in ("camera_backend", "calibrated_at", "config_version"):
            if not isinstance(data[k], str) or not data[k]:
                raise ConfigValidationError(f"field '{k}' must be a non-empty string")

        cfg = cls(
            camera_index=data["camera_index"],
            camera_backend=data["camera_backend"],
            frame_width=data["frame_width"],
            frame_height=data["frame_height"],
            roi_x=data["roi_x"],
            roi_y=data["roi_y"],
            roi_width=data["roi_width"],
            roi_height=data["roi_height"],
            calibrated_at=data["calibrated_at"],
            config_version=data["config_version"],
        )
        cfg.validate()
        return cfg

    # ------------------------------------------------------------------
    def validate(self) -> None:
        """Validate internal consistency; raise ConfigValidationError if bad."""
        if self.frame_width <= 0 or self.frame_height <= 0:
            raise ConfigValidationError(
                f"invalid frame dimensions: {self.frame_width}x{self.frame_height}")

        validate_roi(
            (self.roi_x, self.roi_y, self.roi_width, self.roi_height),
            self.frame_width, self.frame_height,
        )

        # timestamp sanity (do not be strict about format, but it must parse
        # as something ISO-like; the calibration script always writes UTC)
        try:
            datetime.fromisoformat(self.calibrated_at)
        except ValueError as exc:
            raise ConfigValidationError(
                f"calibrated_at is not a valid ISO timestamp: "
                f"{self.calibrated_at!r}") from exc


# --------------------------------------------------------------------------
# ROI validation
# --------------------------------------------------------------------------
def validate_roi(
    roi: Tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    min_side_px: int = MIN_ROI_SIDE_PX,
) -> Tuple[int, int, int, int]:
    """Validate an ROI (x, y, w, h) against the frame dimensions.

    Returns the ROI as a plain int tuple when valid.
    Raises ConfigValidationError with a human-readable reason otherwise.
    """
    if roi is None or len(roi) != 4:
        raise ConfigValidationError(f"ROI must have 4 values (x, y, w, h), got: {roi!r}")

    x, y, w, h = (int(v) for v in roi)

    if w <= 0 or h <= 0:
        raise ConfigValidationError(f"ROI width and height must be positive, got {w}x{h}")
    if w < min_side_px or h < min_side_px:
        raise ConfigValidationError(
            f"ROI is too small ({w}x{h}); minimum side is {min_side_px}px")
    if frame_width <= 0 or frame_height <= 0:
        raise ConfigValidationError(
            f"invalid frame dimensions: {frame_width}x{frame_height}")
    if x < 0 or y < 0:
        raise ConfigValidationError(f"ROI origin must be non-negative, got ({x}, {y})")
    if x + w > frame_width or y + h > frame_height:
        raise ConfigValidationError(
            f"ROI ({x}, {y}, {w}x{h}) extends outside the "
            f"{frame_width}x{frame_height} frame")
    return x, y, w, h


# --------------------------------------------------------------------------
# Persistence (atomic)
# --------------------------------------------------------------------------
def save_config(cfg: CameraConfig, path: str | Path) -> Path:
    """Atomically save the configuration as JSON.

    The file is written to a temp file in the same directory and then moved
    over the destination with os.replace(), which is atomic on Windows and
    POSIX. The config is validated BEFORE any file is touched, so an invalid
    configuration can never replace a good one. Returns the destination Path.
    """
    dest = Path(path)
    cfg.validate()          # fail fast: nothing is written if invalid
    dest.parent.mkdir(parents=True, exist_ok=True)

    payload = cfg.to_dict()
    try:
        # newline='' + utf-8: stable output on Windows (no \r\n surprises in git)
        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=".camera_config_", suffix=".json", dir=str(dest.parent))
        with os.fdopen(tmp_fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, dest)   # atomic on Windows and POSIX
    except OSError as exc:
        # clean up the temp file if the replace itself failed
        try:
            os.unlink(tmp_name)      # noqa: F821 - bound in try branch
        except (NameError, OSError):
            pass
        raise ConfigError(f"could not write configuration to {dest}: {exc}") from exc

    return dest


def load_config(path: str | Path) -> CameraConfig:
    """Load and validate a CameraConfig from a JSON file.

    Raises:
        ConfigNotFoundError    - file does not exist
        ConfigValidationError  - file unreadable as JSON / failed validation
    """
    dest = Path(path)
    if not dest.is_file():
        raise ConfigNotFoundError(f"configuration file not found: {dest}")

    try:
        raw = dest.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"could not read {dest}: {exc}") from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigValidationError(
            f"{dest} is not valid JSON (line {exc.lineno}, column {exc.colno})"
        ) from exc

    return CameraConfig.from_dict(data)


# --------------------------------------------------------------------------
# Helper used by the calibration script
# --------------------------------------------------------------------------
def build_config(
    camera_index: int,
    camera_backend: str,
    frame_width: int,
    frame_height: int,
    roi: Tuple[int, int, int, int],
) -> CameraConfig:
    """Build and validate a CameraConfig from calibration-tool values."""
    cfg = CameraConfig(
        camera_index=camera_index,
        camera_backend=camera_backend,
        frame_width=frame_width,
        frame_height=frame_height,
        roi_x=roi[0],
        roi_y=roi[1],
        roi_width=roi[2],
        roi_height=roi[3],
        calibrated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    cfg.validate()
    return cfg


def find_config(path: Optional[str | Path] = None) -> Path:
    """Default configuration location: <project root>/config/camera_config.json."""
    if path is not None:
        return Path(path)
    return Path(__file__).resolve().parent.parent / "config" / "camera_config.json"
