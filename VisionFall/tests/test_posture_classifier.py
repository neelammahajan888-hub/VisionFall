"""VisionFall - Phase 3 tests: posture classification.

Pure-python tests - no webcam, no OpenCV, no MediaPipe required.
Synthetic landmark fixtures are built from body-geometry knowledge
(normalized image coordinates, y grows DOWNWARD).

Run:  pytest tests/ -v   (from the visionfall folder, venv active)
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import pytest

from visionfall.posture_classifier import (
    BENDING, LYING, SITTING, STANDING, UNKNOWN,
    FrameClassification,
    PostureClassifier,
    PostureSmoother,
    joint_angle_deg,
    torso_inclination_deg,
)

N_LANDMARKS = 33
IDX = {"nose": 0, "ls": 11, "rs": 12, "lh": 23, "rh": 24,
       "lk": 25, "rk": 26, "la": 27, "ra": 28}


def _lm(x: float, y: float, vis: float = 0.95) -> Dict[str, float]:
    return {"x": x, "y": y, "visibility": vis}


def make_landmarks(points: Dict[str, Tuple[float, float, float]]) -> list:
    """Build a 33-landmark list; unspecified landmarks are (0,0,0)."""
    out = [_lm(0.0, 0.0, 0.0) for _ in range(N_LANDMARKS)]
    for name, (x, y, vis) in points.items():
        out[IDX[name]] = _lm(x, y, vis)
    return out


# ----------------------------------------------------------------------
# Synthetic fixtures: one per posture (side-view geometry)
# ----------------------------------------------------------------------
@pytest.fixture
def standing():
    return make_landmarks({
        "ls": (0.30, 0.30, 0.95), "rs": (0.40, 0.30, 0.95),
        "lh": (0.30, 0.50, 0.95), "rh": (0.40, 0.50, 0.95),
        "lk": (0.30, 0.70, 0.90), "rk": (0.40, 0.70, 0.90),
        "la": (0.30, 0.90, 0.85), "ra": (0.40, 0.90, 0.85),
    })


@pytest.fixture
def sitting():
    # upright-ish torso, knees bent ~113 deg, hips at knee level
    return make_landmarks({
        "ls": (0.30, 0.30, 0.95), "rs": (0.40, 0.30, 0.95),
        "lh": (0.30, 0.60, 0.95), "rh": (0.40, 0.60, 0.95),
        "lk": (0.55, 0.62, 0.90), "rk": (0.60, 0.62, 0.90),
        "la": (0.62, 0.85, 0.85), "ra": (0.67, 0.85, 0.85),
    })


@pytest.fixture
def bending():
    # torso at ~45 deg, legs perfectly straight below the hips
    return make_landmarks({
        "ls": (0.30, 0.40, 0.95), "rs": (0.40, 0.40, 0.95),
        "lh": (0.38, 0.48, 0.95), "rh": (0.48, 0.48, 0.95),
        "lk": (0.40, 0.68, 0.90), "rk": (0.50, 0.68, 0.90),
        "la": (0.41, 0.85, 0.85), "ra": (0.51, 0.85, 0.85),
    })


@pytest.fixture
def lying():
    # body horizontal: torso at ~90 deg from vertical
    return make_landmarks({
        "ls": (0.25, 0.50, 0.95), "rs": (0.35, 0.50, 0.95),
        "lh": (0.45, 0.50, 0.95), "rh": (0.55, 0.50, 0.95),
        "lk": (0.65, 0.50, 0.90), "rk": (0.70, 0.52, 0.90),
        "la": (0.80, 0.51, 0.85), "ra": (0.85, 0.53, 0.85),
    })


def feed(cls: PostureClassifier, landmarks, times: int) -> FrameClassification:
    result = None
    for _ in range(times):
        result = cls.classify(landmarks)
    assert result is not None
    return result


# ----------------------------------------------------------------------
# Five-state classification (raw label must be correct immediately;
# smoothed label follows the documented hysteresis)
# ----------------------------------------------------------------------
def test_standing(standing):
    cls = PostureClassifier()
    res = feed(cls, standing, 3)
    assert res.raw_label == STANDING
    assert res.smoothed_label == STANDING
    assert res.valid and res.confidence > 0.5
    assert "upright" in res.reason


def test_sitting(sitting):
    cls = PostureClassifier()
    res = feed(cls, sitting, 3)
    assert res.raw_label == SITTING
    assert res.smoothed_label == SITTING
    assert res.valid


def test_bending(bending):
    cls = PostureClassifier()
    res = feed(cls, bending, 3)
    assert res.raw_label == BENDING
    assert res.smoothed_label == BENDING
    assert res.valid


def test_lying(lying):
    cls = PostureClassifier()
    res = feed(cls, lying, 5)          # LYING needs 3 consecutive frames
    assert res.raw_label == LYING
    assert res.smoothed_label == LYING
    assert res.valid


def test_unknown_low_core_visibility():
    # hips below visibility -> the gate must fire
    cls = PostureClassifier()
    lm = make_landmarks({
        "ls": (0.30, 0.30, 0.95), "rs": (0.40, 0.30, 0.95),
        "lh": (0.30, 0.50, 0.20), "rh": (0.40, 0.50, 0.20),
    })
    res = cls.classify(lm)
    assert res.raw_label == UNKNOWN
    assert res.valid is False
    assert "visibility" in res.reason


# ----------------------------------------------------------------------
# Invalid / degenerate inputs
# ----------------------------------------------------------------------
def test_invalid_landmarks_none():
    res = PostureClassifier().classify(None)
    assert res.raw_label == UNKNOWN and res.valid is False


def test_invalid_landmarks_empty():
    res = PostureClassifier().classify([])
    assert res.valid is False and res.raw_label == UNKNOWN


def test_invalid_landmarks_wrong_shape():
    res = PostureClassifier().classify([{"x": 0.1, "y": 0.1, "visibility": 1.0}] * 10)
    assert res.valid is False and "29" in res.reason


def test_nan_coordinates_rejected():
    lm = make_landmarks({
        "ls": (0.30, 0.30, 0.95), "rs": (0.40, 0.30, 0.95),
        "lh": (float("nan"), 0.50, 0.95), "rh": (0.40, 0.50, 0.95),
    })
    res = PostureClassifier().classify(lm)
    assert res.valid is False and res.raw_label == UNKNOWN


def test_degenerate_torso():
    # all core points collapse to nearly the same spot
    lm = make_landmarks({
        "ls": (0.50, 0.50, 0.95), "rs": (0.501, 0.50, 0.95),
        "lh": (0.50, 0.501, 0.95), "rh": (0.501, 0.501, 0.95),
    })
    res = PostureClassifier().classify(lm)
    assert res.valid is False and "degenerate" in res.reason


def test_invalid_frames_do_not_flip_stable_state(standing):
    cls = PostureClassifier()
    feed(cls, standing, 3)
    assert cls.smoother.stable == STANDING
    for _ in range(5):                       # garbage frames in between
        res = cls.classify(None)
    assert res.smoothed_label == STANDING    # stable state preserved


# ----------------------------------------------------------------------
# Temporal smoothing / hysteresis
# ----------------------------------------------------------------------
def test_single_lying_frame_does_not_produce_lying(lying, standing):
    cls = PostureClassifier()
    feed(cls, standing, 3)                   # establish STANDING
    res = cls.classify(lying)                # ONE noisy horizontal frame
    assert res.raw_label == LYING            # geometry saw a lying frame...
    assert res.smoothed_label == STANDING    # ...but smoothing holds STANDING


def test_lying_requires_three_consecutive_frames(lying, standing):
    cls = PostureClassifier()
    feed(cls, standing, 3)
    cls.classify(lying)
    cls.classify(standing)                   # break the streak
    assert cls.smoother.stable == STANDING
    feed(cls, lying, 3)                      # now a real sustained lie
    assert cls.smoother.stable == LYING


def test_smoothing_rejects_single_frame_flip(sitting, standing):
    cls = PostureClassifier()
    feed(cls, standing, 3)
    cls.classify(sitting)                    # one isolated SITTING frame
    assert cls.smoother.stable == STANDING


def test_smoother_eventual_switch(sitting):
    smoother = PostureSmoother(min_consecutive=2)
    stable = [smoother.update(SITTING) for _ in range(2)]
    assert stable == [UNKNOWN, SITTING]


def test_smoother_reset(sitting):
    smoother = PostureSmoother()
    for _ in range(3):
        smoother.update(SITTING)
    smoother.reset()
    assert smoother.stable == UNKNOWN and not smoother.history


# ----------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------
def test_torso_inclination_upright_is_zero():
    assert torso_inclination_deg((0.5, 0.3), (0.5, 0.5)) == pytest.approx(0.0, abs=1e-6)


def test_torso_inclination_horizontal_is_90():
    assert torso_inclination_deg((0.3, 0.5), (0.5, 0.5)) == pytest.approx(90.0, abs=1e-6)


def test_joint_angle_straight_line_is_180():
    assert joint_angle_deg((0.5, 0.3), (0.5, 0.5), (0.5, 0.7)) == pytest.approx(180.0, abs=1e-6)


def test_joint_angle_right_angle():
    assert joint_angle_deg((0.4, 0.5), (0.5, 0.5), (0.5, 0.6)) == pytest.approx(90.0, abs=1e-6)


def test_thresholds_are_overridable(lying):
    # a stricter lying angle must reject the same lying fixture as UNKNOWN
    strict = PostureClassifier(lying_angle=95.0)
    res = feed(strict, lying, 5)
    assert res.raw_label != LYING



def test_horizontal_body_axis_overrides_camera_distorted_torso_angle():
    """A lying body can project to a near-upright torso vector in 2-D."""
    lm = make_landmarks({
        "ls": (0.20, 0.30, 0.95), "rs": (0.30, 0.30, 0.95),
        "lh": (0.20, 0.50, 0.95), "rh": (0.30, 0.50, 0.95),
        "lk": (0.50, 0.70, 0.90), "rk": (0.55, 0.70, 0.90),
        "la": (1.05, 0.75, 0.85), "ra": (1.10, 0.75, 0.85),
    })
    cls = PostureClassifier()
    result = cls.classify(lm)
    assert result.features["torso_inclination_deg"] < 60.0
    assert result.features["body_axis_inclination_deg"] >= 60.0
    assert result.raw_label == LYING


def test_strict_lying_threshold_applies_to_body_axis_too():
    """The constructor threshold remains the single lying-angle control."""
    lm = make_landmarks({
        "ls": (0.20, 0.30, 0.95), "rs": (0.30, 0.30, 0.95),
        "lh": (0.20, 0.50, 0.95), "rh": (0.30, 0.50, 0.95),
        "lk": (0.50, 0.70, 0.90), "rk": (0.55, 0.70, 0.90),
        "la": (1.05, 0.75, 0.85), "ra": (1.10, 0.75, 0.85),
    })
    result = PostureClassifier(lying_angle=95.0).classify(lm)
    assert result.raw_label != LYING

def test_confidence_within_bounds(sitting):
    res = PostureClassifier().classify(sitting)
    assert 0.0 <= res.confidence <= 0.99
    assert isinstance(res, FrameClassification)
    assert math.isfinite(res.confidence)


def test_forward_leaning_seated_pose_prefers_sitting(sitting):
    """Bent knees near hip height should beat the torso-only lying cue."""
    # Shift the shoulder midpoint sideways enough to exceed the lying angle,
    # while preserving the seated leg geometry.
    sitting[11] = _lm(0.85, 0.30, 0.95)
    sitting[12] = _lm(0.95, 0.30, 0.95)
    res = PostureClassifier().classify(sitting)
    assert res.features["torso_inclination_deg"] >= 60.0
    assert res.raw_label == SITTING
    assert "sitting takes priority" in res.reason


def test_sitting_is_unknown_when_ankles_are_not_visible(sitting):
    """Do not guess sitting from possibly occluded knee points alone."""
    sitting[27] = _lm(0.62, 0.85, 0.10)
    sitting[28] = _lm(0.67, 0.85, 0.10)
    res = PostureClassifier().classify(sitting)
    assert res.features["knee_angle_deg"] is None
    assert res.raw_label == UNKNOWN
    assert "ankle landmarks unavailable" in res.reason


def test_standing_is_not_guessed_when_ankles_are_not_visible(standing):
    """A cropped lower body must not be labelled STANDING from torso alone."""
    standing[27] = _lm(0.30, 0.90, 0.10)
    standing[28] = _lm(0.40, 0.90, 0.10)
    res = PostureClassifier().classify(standing)
    assert res.features["knee_angle_deg"] is None
    assert res.raw_label == UNKNOWN
    assert "ankle landmarks unavailable" in res.reason


def test_foreground_arm_occlusion_does_not_trigger_sitting(sitting):
    """When ankles are occluded, apparent knee proximity alone is insufficient."""
    sitting[27] = _lm(0.62, 0.85, 0.10)
    sitting[28] = _lm(0.67, 0.85, 0.10)
    res = PostureClassifier().classify(sitting)
    assert res.raw_label != SITTING
