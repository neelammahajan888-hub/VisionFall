"""Phase 4 movement tracker tests; synthetic landmarks and timestamps only."""
import math
from types import SimpleNamespace

import pytest

from visionfall.movement_tracker import (
    MovementConfig, MovementTracker, INSUFFICIENT_DATA,
    SUDDEN_DOWN_CANDIDATE, FAST_DOWN, SLOW_DOWN, STATIONARY,
)

def pose(hip_y=0.5, shoulder_y=None, visibility=1.0):
    if shoulder_y is None:
        shoulder_y = hip_y - 0.2
    points = [SimpleNamespace(x=.5, y=.5, visibility=1.0) for _ in range(33)]
    for i in (11, 12):
        points[i] = SimpleNamespace(x=.45 if i == 11 else .55,
                                    y=shoulder_y, visibility=visibility)
    for i in (23, 24):
        points[i] = SimpleNamespace(x=.46 if i == 23 else .54,
                                    y=hip_y, visibility=visibility)
    return points

def test_first_frame_establishes_baseline():
    t = MovementTracker()
    result = t.update(pose(), 1.0)
    assert result.status == INSUFFICIENT_DATA and not result.valid
    assert result.hip_y == pytest.approx(.5)

def test_stationary_person():
    t = MovementTracker()
    t.update(pose(), 0)
    result = t.update(pose(), .1)
    assert result.status == STATIONARY
    assert result.hip_velocity == pytest.approx(0)

def test_slow_downward_movement():
    t = MovementTracker()
    t.update(pose(.5), 0)
    result = t.update(pose(.53), .1)
    assert result.status == SLOW_DOWN
    assert result.hip_velocity == pytest.approx(.3)

def test_fast_downward_movement():
    t = MovementTracker()
    t.update(pose(.4), 0)
    result = t.update(pose(.47), .1)
    assert result.status == FAST_DOWN
    assert result.hip_velocity == pytest.approx(.7)

def test_sudden_candidate_requires_velocity_and_acceleration():
    t = MovementTracker()
    t.update(pose(.40), 0)
    t.update(pose(.42), .1)
    t.update(pose(.47), .2)
    result = t.update(pose(.60), .3)
    assert result.status == SUDDEN_DOWN_CANDIDATE
    assert result.downward_candidate

def test_upward_movement_is_negative():
    t = MovementTracker()
    t.update(pose(.6), 0)
    result = t.update(pose(.5), .1)
    assert result.hip_velocity < 0
    assert result.status == "MOVING_UP"
    assert not result.downward_candidate

def test_constant_speed_has_near_zero_acceleration():
    t = MovementTracker()
    t.update(pose(.2), 0)
    t.update(pose(.23), .1)
    result = t.update(pose(.26), .2)
    assert result.hip_acceleration == pytest.approx(0, abs=1e-9)

def test_missing_landmarks():
    assert MovementTracker().update(None, 0).status == INSUFFICIENT_DATA

def test_incomplete_landmarks():
    assert MovementTracker().update(pose()[:20], 0).status == INSUFFICIENT_DATA

def test_low_visibility():
    assert MovementTracker().update(pose(visibility=.2), 0).status == INSUFFICIENT_DATA

@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("coordinate", ["x", "y"])
def test_nan_or_infinite_coordinates_rejected(bad, coordinate):
    points = pose()
    setattr(points[23], coordinate, bad)
    assert MovementTracker().update(points, 0).status == INSUFFICIENT_DATA

def test_invalid_timestamp_string():
    assert MovementTracker().update(pose(), "bad").status == INSUFFICIENT_DATA

@pytest.mark.parametrize("timestamp", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_timestamp(timestamp):
    assert MovementTracker().update(pose(), timestamp).status == INSUFFICIENT_DATA

def test_nonincreasing_timestamp_resets_with_baseline():
    t = MovementTracker()
    t.update(pose(.4), 1)
    result = t.update(pose(.6), 1)
    assert result.status == INSUFFICIENT_DATA
    assert "increase" in result.reason
    assert t.update(pose(.6), 1.1).hip_velocity == pytest.approx(0)

def test_zero_time_difference_does_not_divide_by_zero():
    t = MovementTracker()
    t.update(pose(), 1)
    assert t.update(pose(.6), 1).hip_velocity is None

def test_irregular_timestamps_use_actual_dt():
    t = MovementTracker()
    t.update(pose(.2), 0)
    result = t.update(pose(.26), .2)
    assert result.hip_velocity == pytest.approx(.3)

def test_actual_dt_not_assumed_fps():
    t = MovementTracker()
    t.update(pose(.1), 10)
    result = t.update(pose(.14), 10.2)
    assert result.hip_velocity == pytest.approx(.2)

def test_large_gap_resets_and_captures_new_baseline():
    t = MovementTracker()
    t.update(pose(.2), 0)
    result = t.update(pose(.8), .6)
    assert result.status == INSUFFICIENT_DATA
    assert "gap" in result.reason
    assert t.update(pose(.8), .7).hip_velocity == pytest.approx(0)

def test_reset_clears_history():
    t = MovementTracker()
    t.update(pose(.2), 0)
    t.update(pose(.3), .1)
    t.reset()
    assert len(t._history) == 0
    assert t.update(pose(.9), 4).status == INSUFFICIENT_DATA

@pytest.mark.parametrize("kwargs", [
    {"slow_velocity": 0}, {"fast_velocity": -1},
    {"sudden_velocity": 0}, {"sudden_acceleration": 0},
    {"max_gap_s": 0}, {"slow_velocity": float("nan")},
    {"slow_velocity": True},
])
def test_invalid_nonpositive_or_nonfinite_thresholds(kwargs):
    with pytest.raises(ValueError):
        MovementConfig(**kwargs)

@pytest.mark.parametrize("kwargs", [
    {"slow_velocity": .7, "fast_velocity": .6},
    {"fast_velocity": 1.2, "sudden_velocity": 1.0},
    {"slow_velocity": .6, "fast_velocity": .6},
])
def test_invalid_threshold_order(kwargs):
    with pytest.raises(ValueError):
        MovementConfig(**kwargs)

@pytest.mark.parametrize("visibility", [-.1, 1.1, float("nan")])
def test_invalid_visibility_threshold(visibility):
    with pytest.raises(ValueError):
        MovementConfig(visibility_min=visibility)

def test_custom_thresholds_are_used():
    config = MovementConfig(slow_velocity=.1, fast_velocity=.2,
                            sudden_velocity=.8, sudden_acceleration=5)
    t = MovementTracker(config)
    t.update(pose(.4), 0)
    result = t.update(pose(.43), .1)
    assert result.status == FAST_DOWN

def test_controlled_sit_constant_speed_is_not_sudden():
    t = MovementTracker()
    t.update(pose(.3), 0)
    t.update(pose(.33), .1)
    result = t.update(pose(.36), .2)
    assert result.status == SLOW_DOWN
    assert not result.downward_candidate
    assert result.hip_acceleration == pytest.approx(0, abs=1e-9)

def test_single_fast_frame_cannot_be_sudden_candidate():
    t = MovementTracker()
    t.update(pose(.3), 0)
    result = t.update(pose(.45), .1)
    assert result.status == FAST_DOWN
    assert not result.downward_candidate
    assert result.hip_acceleration is None

def test_history_is_bounded():
    t = MovementTracker()
    for i in range(20):
        t.update(pose(.2 + i * .001), i * .01)
    assert len(t._history) <= t.config.history_size

def test_valid_measurements_are_finite():
    t = MovementTracker()
    t.update(pose(.2), 0)
    result = t.update(pose(.25), .1)
    for value in (result.hip_y, result.torso_y, result.hip_velocity,
                  result.torso_velocity):
        assert math.isfinite(value)

def test_torso_midpoint_is_midpoint_of_hip_and_shoulder():
    result = MovementTracker().update(pose(.6, .2), 0)
    assert result.torso_y == pytest.approx(.4)

def test_missing_one_shoulder_rejected():
    points = pose()
    points[12].visibility = 0
    assert MovementTracker().update(points, 0).status == INSUFFICIENT_DATA

def test_upward_acceleration_never_becomes_downward_candidate():
    t = MovementTracker()
    t.update(pose(.8), 0)
    t.update(pose(.7), .1)
    result = t.update(pose(.5), .2)
    assert result.hip_velocity < 0
    assert not result.downward_candidate

def pose_with_torso(hip_y, shoulder_x=.5, shoulder_y=None, hip_x=.5):
    if shoulder_y is None:
        shoulder_y = hip_y - .2
    points = pose(hip_y, shoulder_y)
    for i in (11, 12):
        points[i].x = shoulder_x + (-.01 if i == 11 else .01)
    for i in (23, 24):
        points[i].x = hip_x + (-.01 if i == 23 else .01)
    return points

def test_rapid_descent_followed_by_sustained_horizontal_torso_confirms_fall_like_event():
    tracker = MovementTracker()
    tracker.update(pose_with_torso(.40), 0.0)
    tracker.update(pose_with_torso(.42), 0.1)
    tracker.update(pose_with_torso(.47), 0.2)
    candidate = tracker.update(pose_with_torso(.60, shoulder_x=.72, shoulder_y=.58), 0.3)
    assert candidate.fall_candidate
    assert not candidate.fall_confirmed
    tracker.update(pose_with_torso(.60, shoulder_x=.72, shoulder_y=.58), 0.4)
    confirmed = tracker.update(pose_with_torso(.60, shoulder_x=.72, shoulder_y=.58), 0.5)
    assert confirmed.fall_confirmed
    assert confirmed.status == "FALL_LIKE_EVENT"


def test_candidate_persists_while_person_becomes_stationary():
    tracker = MovementTracker()
    tracker.update(pose_with_torso(.40), 0.0, posture_label="STANDING")
    tracker.update(pose_with_torso(.42), 0.1, posture_label="STANDING")
    candidate = tracker.update(
        pose_with_torso(.60, shoulder_x=.72, shoulder_y=.58),
        0.2,
        posture_label="LYING",
    )
    assert candidate.fall_candidate
    pending = tracker.update(
        pose_with_torso(.60, shoulder_x=.72, shoulder_y=.58),
        0.3,
        posture_label="LYING",
    )
    assert pending.fall_candidate
    assert not pending.fall_confirmed


def test_lying_posture_can_confirm_when_torso_angle_is_below_threshold():
    """Stable LYING posture from the classifier is stronger than one distorted
    torso-angle measurement from the camera."""
    tracker = MovementTracker()
    tracker.update(pose_with_torso(.40), 0.0, posture_label="STANDING")
    tracker.update(pose_with_torso(.42), 0.1, posture_label="STANDING")
    # Torso angle is about 52 degrees here, below the 55-degree fallback cue.
    lying = pose_with_torso(.55, shoulder_x=.62, shoulder_y=.46)
    tracker.update(lying, 0.2, posture_label="LYING")
    tracker.update(lying, 0.3, posture_label="LYING")
    confirmed = tracker.update(lying, 0.4, posture_label="LYING")
    assert confirmed.fall_confirmed
    assert confirmed.status == "FALL_LIKE_EVENT"


def test_candidate_clears_after_sitting_recovery():
    tracker = MovementTracker()
    tracker.update(pose_with_torso(.40), 0.0, posture_label="STANDING")
    tracker.update(pose_with_torso(.42), 0.1, posture_label="STANDING")
    tracker.update(
        pose_with_torso(.60, shoulder_x=.72, shoulder_y=.58),
        0.2,
        posture_label="UNKNOWN",
    )
    first = tracker.update(pose_with_torso(.52), 0.3, posture_label="SITTING")
    second = tracker.update(pose_with_torso(.52), 0.4, posture_label="SITTING")
    assert first.fall_candidate
    assert not first.fall_confirmed
    assert second.fall_state == "NORMAL"
    assert not second.fall_candidate


def test_confirmed_event_clears_after_sitting_recovery():
    tracker = MovementTracker()
    tracker.update(pose_with_torso(.40), 0.0, posture_label="STANDING")
    tracker.update(pose_with_torso(.42), 0.1, posture_label="STANDING")
    lying = pose_with_torso(.60, shoulder_x=.72, shoulder_y=.58)
    tracker.update(lying, 0.2, posture_label="LYING")
    tracker.update(lying, 0.3, posture_label="LYING")
    assert tracker.update(lying, 0.4, posture_label="LYING").fall_confirmed

    tracker.update(pose_with_torso(.52), 0.5, posture_label="SITTING")
    recovered = tracker.update(pose_with_torso(.52), 0.6, posture_label="SITTING")
    assert not recovered.fall_confirmed
    assert recovered.fall_state == "NORMAL"
    assert recovered.status == "RECOVERY"


def test_starting_lying_does_not_create_candidate_or_event():
    tracker = MovementTracker()
    lying = pose_with_torso(.60, shoulder_x=.72, shoulder_y=.58)
    tracker.update(lying, 0.0, posture_label="LYING")
    result = tracker.update(lying, 0.1, posture_label="LYING")
    assert not result.fall_candidate
    assert not result.fall_confirmed
    assert result.fall_state == "NORMAL"

def test_normal_upright_slow_sitting_does_not_confirm_fall():
    tracker = MovementTracker()
    tracker.update(pose_with_torso(.30), 0.0)
    tracker.update(pose_with_torso(.33), 0.1)
    result = tracker.update(pose_with_torso(.36), 0.2)
    assert not result.fall_confirmed


def test_horizontal_movement_is_not_reported_as_stationary():
    tracker = MovementTracker()
    first = pose_with_torso(.5, shoulder_x=.5, hip_x=.5)
    second = pose_with_torso(.5, shoulder_x=.5, hip_x=.60)
    tracker.update(first, 0.0)
    result = tracker.update(second, 0.1)
    assert result.status == "MOVING_LATERALLY"
    assert result.hip_horizontal_velocity == pytest.approx(1.0)


def test_rapid_descent_can_be_detected_across_multiple_samples():
    tracker = MovementTracker()
    tracker.update(pose_with_torso(.40), 0.0)
    tracker.update(pose_with_torso(.42), 0.1)
    tracker.update(pose_with_torso(.47), 0.2)
    result = tracker.update(
        pose_with_torso(.60, shoulder_x=.72, shoulder_y=.58), 0.3
    )
    assert result.fall_candidate
    assert "Descent candidate" in result.reason


def test_slow_intentional_lying_down_does_not_confirm_fall():
    tracker = MovementTracker()
    # Gradual hip descent remains below the fast-descent threshold while
    # the torso progressively rotates toward horizontal.
    samples = [
        (.30, .10, .50), (.33, .13, .55), (.36, .17, .60),
        (.39, .22, .65), (.42, .27, .70), (.45, .32, .75),
        (.48, .37, .80), (.51, .42, .85),
    ]
    for index, (hip_y, shoulder_y, shoulder_x) in enumerate(samples):
        result = tracker.update(
            pose_with_torso(hip_y, shoulder_x=shoulder_x, shoulder_y=shoulder_y),
            index * 0.1
        )
    assert not result.fall_confirmed
    assert result.status != "FALL_LIKE_EVENT"


def test_fall_confirmation_remains_stable_after_confirmation():
    tracker = MovementTracker()
    tracker.update(pose_with_torso(.40), 0.0)
    tracker.update(pose_with_torso(.42), 0.1)
    tracker.update(pose_with_torso(.47), 0.2)
    lying = pose_with_torso(.60, shoulder_x=.72, shoulder_y=.58)
    tracker.update(lying, 0.3)
    tracker.update(lying, 0.4)
    confirmed = tracker.update(lying, 0.5)
    assert confirmed.fall_confirmed
    still_down = tracker.update(lying, 0.6)
    assert still_down.fall_confirmed
    assert still_down.status == "FALL_LIKE_EVENT"


def test_missing_tracking_is_insufficient_not_stationary_then_rebaseline():
    tracker = MovementTracker()
    tracker.update(pose(.4), 0.0)
    missing = tracker.update(None, 0.1)
    assert missing.status == INSUFFICIENT_DATA
    assert not missing.valid
    assert tracker.update(pose(.4), 0.2).status == INSUFFICIENT_DATA
    recovered = tracker.update(pose(.45), 0.3)
    assert recovered.valid
    assert recovered.hip_velocity == pytest.approx(.5)


def test_velocity_uses_rolling_timestamp_window_to_reduce_single_frame_jitter():
    tracker = MovementTracker()
    tracker.update(pose(.50), 0.0)
    tracker.update(pose(.51), 0.1)
    result = tracker.update(pose(.52), 0.2)
    assert result.hip_velocity == pytest.approx(.1, abs=1e-6)
    # A one-frame landmark spike is averaged over the short recent window.
    jitter = tracker.update(pose(.60), 0.3)
    assert jitter.hip_velocity < 1.0


def test_confirmed_event_stays_latched_until_recovery_or_reset():
    tracker = MovementTracker()
    tracker.update(pose_with_torso(.40), 0.0)
    tracker.update(pose_with_torso(.42), 0.1)
    tracker.update(pose_with_torso(.47), 0.2)
    lying = pose_with_torso(.60, shoulder_x=.72, shoulder_y=.58)
    tracker.update(lying, 0.3)
    tracker.update(lying, 0.4)
    confirmed = tracker.update(lying, 0.5)
    assert confirmed.fall_confirmed
    for index in range(6, 20):
        still_down = tracker.update(lying, index * 0.1)
    assert still_down.fall_confirmed
    assert still_down.status == "FALL_LIKE_EVENT"


def test_recovery_clears_confirmed_event():
    tracker = MovementTracker()
    tracker.update(pose_with_torso(.40), 0.0)
    tracker.update(pose_with_torso(.42), 0.1)
    tracker.update(pose_with_torso(.47), 0.2)
    lying = pose_with_torso(.60, shoulder_x=.72, shoulder_y=.58)
    tracker.update(lying, 0.3)
    tracker.update(lying, 0.4)
    assert tracker.update(lying, 0.5).fall_confirmed
    recovered = tracker.update(pose_with_torso(.40), 0.6)
    assert not recovered.fall_confirmed
    assert recovered.status == "RECOVERY"


def test_velocity_window_falls_back_to_actual_pair_when_gap_exceeds_window():
    tracker = MovementTracker()
    tracker.update(pose(.30), 0.0)
    result = tracker.update(pose(.40), 0.22)
    assert result.hip_velocity == pytest.approx(.10 / .22)


def test_continuous_multi_frame_fall_with_gradual_tilt_confirms():
    """A realistic fall where torso tilt and descent evolve over multiple frames."""
    tracker = MovementTracker()
    # Baseline standing upright
    tracker.update(pose_with_torso(0.40, shoulder_x=0.50, shoulder_y=0.20), 0.0, posture_label="STANDING")
    tracker.update(pose_with_torso(0.41, shoulder_x=0.51, shoulder_y=0.22), 0.1, posture_label="STANDING")

    # Mid-fall descent frames: person begins pitching forward/downward
    tracker.update(pose_with_torso(0.45, shoulder_x=0.55, shoulder_y=0.28), 0.2, posture_label="UNKNOWN")
    cand = tracker.update(pose_with_torso(0.53, shoulder_x=0.62, shoulder_y=0.38), 0.3, posture_label="UNKNOWN")
    assert cand.fall_candidate or tracker.fall_state in ("FALL_CANDIDATE", "FALL_LIKE_EVENT")

    # Person lands on floor/bed in horizontal posture
    lying_frame = pose_with_torso(0.60, shoulder_x=0.72, shoulder_y=0.58)
    tracker.update(lying_frame, 0.4, posture_label="LYING")
    tracker.update(lying_frame, 0.5, posture_label="LYING")
    confirmed = tracker.update(lying_frame, 0.6, posture_label="LYING")
    assert confirmed.fall_confirmed
    assert confirmed.fall_state == "FALL_LIKE_EVENT"


def test_temporary_tracking_loss_during_candidate_does_not_clear_candidate():
    """A brief MediaPipe tracking dropout (e.g. motion blur on impact) must not reset candidate."""
    tracker = MovementTracker()
    tracker.update(pose_with_torso(0.40), 0.0, posture_label="STANDING")
    tracker.update(pose_with_torso(0.42), 0.1, posture_label="STANDING")
    tracker.update(pose_with_torso(0.47), 0.2, posture_label="STANDING")

    # Rapid descent candidate
    cand = tracker.update(pose_with_torso(0.60, shoulder_x=0.72, shoulder_y=0.58), 0.3)
    assert cand.fall_candidate

    # Tracking dropout (single missing frame)
    gap = tracker.update(None, 0.35)
    assert gap.status == INSUFFICIENT_DATA
    assert gap.fall_candidate  # candidate state machine is preserved!

    # Tracking resumes with person lying down
    lying = pose_with_torso(0.60, shoulder_x=0.72, shoulder_y=0.58)
    tracker.update(lying, 0.40, posture_label="LYING")
    tracker.update(lying, 0.45, posture_label="LYING")
    confirmed = tracker.update(lying, 0.50, posture_label="LYING")
    assert confirmed.fall_confirmed
    assert confirmed.fall_state == "FALL_LIKE_EVENT"


def test_bed_fall_with_occluded_ankles_and_modest_hip_drop_confirms():
    """Falling onto a bed: hip lands on mattress (modest hip drop), torso drops
    substantially onto pillow/bed, ankles are occluded (posture_label=None),
    and torso angle rests around 50 deg."""
    tracker = MovementTracker()
    # Baseline standing upright: hip=0.40, torso=(0.40+0.20)/2 = 0.30
    tracker.update(pose_with_torso(0.40, shoulder_x=0.50, shoulder_y=0.20), 0.0, posture_label="STANDING")
    tracker.update(pose_with_torso(0.41, shoulder_x=0.50, shoulder_y=0.21), 0.1, posture_label="STANDING")

    # Rapid descent onto bed: torso plunges down
    tracker.update(pose_with_torso(0.45, shoulder_x=0.56, shoulder_y=0.30), 0.2)
    # At t=0.3: hip=0.50, shoulder=0.42, shoulder_x=0.60 -> angle ~ 51 deg, torso=0.46 (torso drop 0.16)
    bed_pose = pose_with_torso(0.50, shoulder_x=0.60, shoulder_y=0.42)
    cand = tracker.update(bed_pose, 0.3)
    assert cand.fall_candidate

    # Sustained lying on bed: ankles occluded so posture_label=None
    tracker.update(bed_pose, 0.4, posture_label=None)
    tracker.update(bed_pose, 0.5, posture_label=None)
    confirmed = tracker.update(bed_pose, 0.6, posture_label=None)
    assert confirmed.fall_confirmed
    assert confirmed.fall_state == "FALL_LIKE_EVENT"


def test_inverted_head_down_fall_does_not_calculate_as_upright():
    """If head is lower than hips, angle must be >= 90 deg (not upright)."""
    tracker = MovementTracker()
    tracker.update(pose_with_torso(0.40, shoulder_y=0.20), 0.0)
    # Inverted pose: shoulder_y=0.65 > hip_y=0.50 (head down toward floor)
    inverted = pose_with_torso(0.50, shoulder_x=0.52, shoulder_y=0.65)
    res = tracker.update(inverted, 0.1)
    assert res.torso_angle_deg is not None
    assert res.torso_angle_deg >= 90.0


def test_single_noisy_angle_while_down_does_not_trigger_false_recovery():
    """While down after fall descent, a brief angle glitch (e.g. 40 deg)
    with hip still down must not clear candidate."""
    tracker = MovementTracker()
    tracker.update(pose_with_torso(0.40), 0.0, posture_label="STANDING")
    tracker.update(pose_with_torso(0.42), 0.1, posture_label="STANDING")
    tracker.update(pose_with_torso(0.47), 0.2, posture_label="STANDING")
    tracker.update(pose_with_torso(0.60, shoulder_x=0.72, shoulder_y=0.58), 0.3)
    assert tracker.fall_state == "FALL_CANDIDATE"

    # Glitch frame: torso angle slightly steeper (e.g. 40 deg), but hip is still down at 0.60
    glitch = pose_with_torso(0.60, shoulder_x=0.58, shoulder_y=0.45)
    result = tracker.update(glitch, 0.4, posture_label=None)
    assert result.fall_candidate  # Not cleared as recovery!


def test_floor_fall_with_bent_knees_and_sitting_label_confirms():
    """Real-world failure case: person falls to the floor with bent knees,
    classifier mislabels posture as SITTING, and camera perspective makes 2D torso
    angle around 44-45 deg. Must confirm as a fall-like event!"""
    tracker = MovementTracker()
    # Baseline upright standing: hip at 0.38, torso at 0.28
    tracker.update(pose_with_torso(0.38, shoulder_x=0.50, shoulder_y=0.18), 0.0, posture_label="STANDING")
    tracker.update(pose_with_torso(0.39, shoulder_x=0.50, shoulder_y=0.19), 0.1, posture_label="STANDING")

    # Downward fall descent to floor
    tracker.update(pose_with_torso(0.45, shoulder_x=0.56, shoulder_y=0.29), 0.2)
    # Floor pose: hip_y=0.518, shoulder_y=0.392 -> torso_y=0.455, dx=0.12, dy=0.126 -> angle=43.6 deg
    floor_pose = pose_with_torso(0.518, shoulder_x=0.62, shoulder_y=0.392)
    cand = tracker.update(floor_pose, 0.3)
    assert cand.fall_candidate

    # Lying on floor with bent legs (posture classifier reports SITTING)
    tracker.update(floor_pose, 0.4, posture_label="SITTING")
    tracker.update(floor_pose, 0.5, posture_label="SITTING")
    confirmed = tracker.update(floor_pose, 0.6, posture_label="SITTING")
    assert confirmed.fall_confirmed
    assert confirmed.fall_state == "FALL_LIKE_EVENT"
    assert confirmed.status == "FALL_LIKE_EVENT"


