"""VisionFall Phase 4B: time-based movement and fall-like event tracking.

Pure Python: accepts MediaPipe-like landmark objects or dictionaries and does
not import OpenCV or MediaPipe. Coordinates are normalized image coordinates;
positive image-Y movement is downward.

The movement classifier and fall-event state machine are intentionally separate:
a person may be LYING + STATIONARY without being a fall event. A fall-like event
requires temporal evidence of a transition from an upright state, followed by
sustained evidence of a down/lying state. Recovery clears unconfirmed
candidates promptly and clears confirmed events after a stable return to an
upright posture.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Optional, Sequence, Tuple

__all__ = [
    "MovementConfig", "MovementResult", "MovementTracker",
    "INSUFFICIENT_DATA", "SUDDEN_DOWN_CANDIDATE", "FAST_DOWN",
    "SLOW_DOWN", "STATIONARY",
]

INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
SUDDEN_DOWN_CANDIDATE = "SUDDEN_DOWN_CANDIDATE"
FAST_DOWN = "FAST_DOWN"
SLOW_DOWN = "SLOW_DOWN"
STATIONARY = "STATIONARY"


@dataclass(frozen=True)
class MovementConfig:
    slow_velocity: float = 0.15
    fast_velocity: float = 0.45
    sudden_velocity: float = 0.85
    sudden_acceleration: float = 2.00
    visibility_min: float = 0.5
    max_gap_s: float = 0.50
    velocity_window_s: float = 0.20
    history_size: int = 3

    # Fall-transition evidence.
    fall_drop_min: float = 0.07
    lying_angle_deg: float = 55.0
    lying_confirm_samples: int = 3
    candidate_timeout_s: float = 3.0
    recovery_confirm_samples: int = 2

    def __post_init__(self) -> None:
        values = (
            self.slow_velocity, self.fast_velocity, self.sudden_velocity,
            self.sudden_acceleration, self.visibility_min, self.max_gap_s,
            self.velocity_window_s, self.fall_drop_min, self.lying_angle_deg,
            self.candidate_timeout_s,
        )
        if not all(
            isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v) for v in values
        ):
            raise ValueError("Movement thresholds must be finite numbers.")
        if min(
            self.slow_velocity, self.fast_velocity, self.sudden_velocity,
            self.sudden_acceleration, self.max_gap_s, self.candidate_timeout_s
        ) <= 0:
            raise ValueError(
                "Movement thresholds, max_gap_s, and candidate_timeout_s must be positive."
            )
        if not self.slow_velocity < self.fast_velocity < self.sudden_velocity:
            raise ValueError("Velocity thresholds must satisfy slow < fast < sudden.")
        if self.fall_drop_min <= 0 or not 0 < self.lying_angle_deg < 90:
            raise ValueError(
                "fall_drop_min must be positive and lying_angle_deg between 0 and 90."
            )
        if (
            isinstance(self.lying_confirm_samples, bool)
            or not isinstance(self.lying_confirm_samples, int)
            or self.lying_confirm_samples < 2
        ):
            raise ValueError("lying_confirm_samples must be an integer of at least 2.")
        if (
            isinstance(self.recovery_confirm_samples, bool)
            or not isinstance(self.recovery_confirm_samples, int)
            or self.recovery_confirm_samples < 1
        ):
            raise ValueError("recovery_confirm_samples must be an integer of at least 1.")
        if not 0.0 <= self.visibility_min <= 1.0:
            raise ValueError("visibility_min must be between 0 and 1.")
        if (
            isinstance(self.history_size, bool)
            or not isinstance(self.history_size, int)
            or self.history_size < 3
        ):
            raise ValueError("history_size must be an integer of at least 3.")


@dataclass(frozen=True)
class MovementResult:
    valid: bool
    hip_y: Optional[float]
    torso_y: Optional[float]
    hip_velocity: Optional[float]
    torso_velocity: Optional[float]
    hip_acceleration: Optional[float]
    torso_acceleration: Optional[float]
    downward_candidate: bool
    status: str
    reason: str
    torso_angle_deg: Optional[float] = None
    fall_candidate: bool = False
    fall_confirmed: bool = False
    hip_horizontal_velocity: Optional[float] = None
    fall_state: str = "NORMAL"
    hip_drop: Optional[float] = None
    torso_drop: Optional[float] = None
    confidence: float = 0.0
    confirmation_count: int = 0
    confirmation_target: int = 0


@dataclass(frozen=True)
class _Sample:
    timestamp: float
    hip_y: float
    torso_y: float
    shoulder_x: float
    hip_x: float
    shoulder_y: float = 0.0


def _field(point: Any, name: str) -> float:
    value = point[name] if isinstance(point, dict) else getattr(point, name)
    return float(value)


def _midpoint_y(
    a: Any, b: Any, visibility_min: float
) -> Optional[Tuple[float, float, float]]:
    try:
        ax, ay = _field(a, "x"), _field(a, "y")
        bx, by = _field(b, "x"), _field(b, "y")
        av, bv = _field(a, "visibility"), _field(b, "visibility")
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(v) for v in (ax, ay, bx, by, av, bv)):
        return None
    if av < visibility_min or bv < visibility_min:
        return None
    return ((ax + bx) / 2.0, (ay + by) / 2.0, min(av, bv))


class MovementTracker:
    """Calculate movement and maintain a temporal fall-event state machine.

    `posture_label` is optional for backwards compatibility with the Phase 4
    pure movement API. The live camera passes the stable posture label from
    `PostureClassifier`, allowing fall confirmation/recovery to use the same
    temporally smoothed posture decision shown to the operator.
    """

    _UPRIGHT_POSTURES = {"STANDING", "SITTING", "BENDING"}
    _LYING_POSTURE = "LYING"

    def __init__(self, config: Optional[MovementConfig] = None) -> None:
        self.config = config or MovementConfig()
        self._history: Deque[_Sample] = deque(maxlen=self.config.history_size)

        self._lying_count = 0
        self._recovery_count = 0

        self._fall_confirmed = False
        self._fall_candidate_time: Optional[float] = None
        self._fall_start_hip_y: Optional[float] = None
        self._fall_start_torso_y: Optional[float] = None

        self._descent_start_hip_y: Optional[float] = None
        self._descent_start_torso_y: Optional[float] = None
        self._descent_count = 0
        self._last_posture_label: Optional[str] = None

        self._recent_upright_time: Optional[float] = None
        self._upright_baseline_hip_y: Optional[float] = None
        self._upright_baseline_torso_y: Optional[float] = None

    @property
    def fall_state(self) -> str:
        if self._fall_confirmed:
            return "FALL_LIKE_EVENT"
        if self._fall_candidate_time is not None:
            return "FALL_CANDIDATE"
        return "NORMAL"

    def reset(self) -> None:
        self._history.clear()
        self._lying_count = 0
        self._recovery_count = 0
        self._fall_confirmed = False
        self._fall_candidate_time = None
        self._fall_start_hip_y = None
        self._fall_start_torso_y = None
        self._descent_start_hip_y = None
        self._descent_start_torso_y = None
        self._descent_count = 0
        self._last_posture_label = None
        self._recent_upright_time = None
        self._upright_baseline_hip_y = None
        self._upright_baseline_torso_y = None

    def _invalid(
        self, reason: str, hip_y=None, torso_y=None, confidence: float = 0.0
    ) -> MovementResult:
        return MovementResult(
            False, hip_y, torso_y, None, None, None, None,
            False, INSUFFICIENT_DATA, reason,
            torso_angle_deg=None,
            fall_candidate=self._fall_candidate_time is not None and not self._fall_confirmed,
            fall_confirmed=self._fall_confirmed,
            hip_horizontal_velocity=None,
            fall_state=self.fall_state,
            hip_drop=None,
            torso_drop=None,
            confidence=confidence,
            confirmation_count=self._lying_count,
            confirmation_target=self.config.lying_confirm_samples,
        )

    def _clear_candidate(self) -> None:
        self._fall_candidate_time = None
        self._fall_start_hip_y = None
        self._fall_start_torso_y = None
        self._lying_count = 0
        self._recovery_count = 0

    def _clear_confirmed(self) -> None:
        self._fall_confirmed = False
        self._clear_candidate()

    def update(
        self,
        landmarks: Optional[Sequence[Any]],
        timestamp: float,
        posture_label: Optional[str] = None,
    ) -> MovementResult:
        """Update movement and fall state from one timestamped pose.

        `posture_label` should be the stable label from PostureClassifier when
        available. Invalid frames reset the tracking baseline but do not invent
        a stationary or fall state, nor do brief dropouts wipe an active fall candidate.
        """
        try:
            ts = float(timestamp)
        except (TypeError, ValueError, OverflowError):
            self.reset()
            return self._invalid("Timestamp is not a finite number.")
        if not math.isfinite(ts):
            self.reset()
            return self._invalid("Timestamp is not a finite number.")

        if landmarks is None:
            self._history.clear()
            self._descent_count = 0
            self._descent_start_hip_y = None
            self._descent_start_torso_y = None
            return self._invalid("Pose landmarks are missing.")

        try:
            if len(landmarks) <= 24:
                self._history.clear()
                self._descent_count = 0
                self._descent_start_hip_y = None
                self._descent_start_torso_y = None
                return self._invalid("At least 25 pose landmarks are required.")
            sh = _midpoint_y(
                landmarks[11], landmarks[12], self.config.visibility_min
            )
            hp = _midpoint_y(
                landmarks[23], landmarks[24], self.config.visibility_min
            )
        except (TypeError, IndexError):
            self._history.clear()
            self._descent_count = 0
            self._descent_start_hip_y = None
            self._descent_start_torso_y = None
            return self._invalid("Pose landmarks are incomplete.")

        if sh is None or hp is None:
            self._history.clear()
            self._descent_count = 0
            self._descent_start_hip_y = None
            self._descent_start_torso_y = None
            return self._invalid(
                "Shoulder or hip landmarks are invalid or below visibility threshold."
            )

        hip_x, hip_y, hip_vis = hp[0], hp[1], hp[2]
        shoulder_x, shoulder_y, shoulder_vis = sh[0], sh[1], sh[2]
        torso_y = (hip_y + shoulder_y) / 2.0
        current = _Sample(ts, hip_y, torso_y, shoulder_x, hip_x, shoulder_y)
        conf = (hip_vis + shoulder_vis) / 2.0

        # Torso angle away from vertical:
        # In normalized coords, image Y grows downward. An upright person has
        # shoulder_y < hip_y (dy > 0). If dy <= 0 (horizontal or inverted),
        # angle is 90 deg.
        dx = abs(current.hip_x - current.shoulder_x)
        dy = hip_y - shoulder_y
        if dy <= 0:
            torso_angle = 90.0
        else:
            torso_angle = math.degrees(math.atan2(dx, dy))

        if not self._history:
            self._history.append(current)
            self._last_posture_label = posture_label
            is_initial_upright = (
                posture_label in self._UPRIGHT_POSTURES
                if posture_label in self._UPRIGHT_POSTURES
                else torso_angle < 35.0
            )
            if is_initial_upright:
                self._recent_upright_time = ts
                self._upright_baseline_hip_y = hip_y
                self._upright_baseline_torso_y = torso_y
            return self._invalid(
                "Baseline captured; waiting for another valid sample.",
                hip_y, torso_y, confidence=conf
            )

        previous = self._history[-1]
        dt = ts - previous.timestamp
        if dt <= 0:
            self.reset()
            self._history.append(current)
            self._last_posture_label = posture_label
            return self._invalid(
                "Timestamp must increase; tracking reset with a fresh baseline.",
                hip_y, torso_y, confidence=conf
            )
        if dt > self.config.max_gap_s:
            self.reset()
            self._history.append(current)
            self._last_posture_label = posture_label
            return self._invalid(
                "Sample gap exceeded max_gap_s; fresh baseline captured.",
                hip_y, torso_y, confidence=conf
            )

        previous_posture = self._last_posture_label
        hip_step_v = (hip_y - previous.hip_y) / dt
        torso_step_v = (torso_y - previous.torso_y) / dt

        hip_a = torso_a = None
        if len(self._history) >= 2:
            prior = self._history[-2]
            prior_dt = previous.timestamp - prior.timestamp
            if prior_dt > 0:
                prior_hip_v = (previous.hip_y - prior.hip_y) / prior_dt
                prior_torso_v = (previous.torso_y - prior.torso_y) / prior_dt
                hip_a = (hip_step_v - prior_hip_v) / dt
                torso_a = (torso_step_v - prior_torso_v) / dt

        # Least-squares slope over a short rolling time window dampens landmark
        # jitter while retaining timestamp-based units (normalized units/sec).
        cfg = self.config
        window_samples = [
            sample for sample in (*self._history, current)
            if ts - sample.timestamp <= cfg.velocity_window_s
        ]
        if len(window_samples) < 2:
            window_samples = [previous, current]

        def window_slope(attribute: str) -> float:
            times = [sample.timestamp for sample in window_samples]
            values = [getattr(sample, attribute) for sample in window_samples]
            mean_t = sum(times) / len(times)
            mean_v = sum(values) / len(values)
            denominator = sum((value - mean_t) ** 2 for value in times)
            if denominator <= 1e-12:
                return 0.0
            return sum(
                (t_value - mean_t) * (v_value - mean_v)
                for t_value, v_value in zip(times, values)
            ) / denominator

        hip_v = window_slope("hip_y")
        torso_v = window_slope("torso_y")
        hip_x_v = window_slope("hip_x")

        previous_dx = abs(previous.hip_x - previous.shoulder_x)
        previous_dy = previous.hip_y - previous.shoulder_y
        if previous_dy <= 0:
            previous_angle = 90.0
        else:
            previous_angle = math.degrees(math.atan2(previous_dx, previous_dy))

        self._history.append(current)

        sudden = (
            (
                hip_step_v >= cfg.sudden_velocity
                and hip_a is not None
                and hip_a >= cfg.sudden_acceleration
            )
            or (
                torso_step_v >= cfg.sudden_velocity
                and torso_a is not None
                and torso_a >= cfg.sudden_acceleration
            )
        )

        # Movement status describes motion in either direction, independently
        # of the fall-event state.
        if hip_v >= cfg.slow_velocity or torso_v >= cfg.slow_velocity:
            status, reason = SLOW_DOWN, "Downward movement detected."
            if hip_v >= cfg.fast_velocity or torso_v >= cfg.fast_velocity:
                status, reason = FAST_DOWN, "Fast downward movement detected."
            if sudden:
                status, reason = (
                    SUDDEN_DOWN_CANDIDATE,
                    "Downward velocity and acceleration exceed sudden thresholds.",
                )
        elif hip_v <= -cfg.slow_velocity or torso_v <= -cfg.slow_velocity:
            status, reason = (
                "MOVING_UP",
                "Upward movement detected (negative image-Y velocity).",
            )
        elif abs(hip_x_v) >= cfg.slow_velocity:
            status, reason = (
                "MOVING_LATERALLY",
                "Horizontal hip-centre movement detected.",
            )
        else:
            status, reason = (
                STATIONARY,
                "Measured hip and torso movement are below movement thresholds.",
            )

        # Maintain recent upright history and baseline standing heights
        is_upright = (
            posture_label in self._UPRIGHT_POSTURES
            if posture_label in self._UPRIGHT_POSTURES
            else torso_angle < 35.0
        )
        if is_upright:
            self._recent_upright_time = ts
            if hip_v < cfg.slow_velocity and torso_v < cfg.slow_velocity:
                self._upright_baseline_hip_y = hip_y
                self._upright_baseline_torso_y = torso_y

        # Build a descent run using both hip and torso downward motion.
        step_down = max(hip_step_v, torso_step_v)
        window_down = max(hip_v, torso_v)
        if step_down >= cfg.slow_velocity or window_down >= cfg.slow_velocity:
            if self._descent_count == 0:
                self._descent_start_hip_y = (
                    self._upright_baseline_hip_y
                    if self._upright_baseline_hip_y is not None
                    else previous.hip_y
                )
                self._descent_start_torso_y = (
                    self._upright_baseline_torso_y
                    if self._upright_baseline_torso_y is not None
                    else previous.torso_y
                )
            self._descent_count += 1
        else:
            self._descent_count = 0
            self._descent_start_hip_y = None
            self._descent_start_torso_y = None

        hip_descent = (
            hip_y - self._descent_start_hip_y
            if self._descent_start_hip_y is not None else 0.0
        )
        torso_descent = (
            torso_y - self._descent_start_torso_y
            if self._descent_start_torso_y is not None else 0.0
        )
        descent_drop = max(hip_descent, torso_descent)

        # Retain recent upright history: a human fall takes several frames to
        # descend. By peak descent velocity, frame N-1 is already in mid-fall.
        prior_upright = bool(
            (
                self._recent_upright_time is not None
                and (ts - self._recent_upright_time) <= 2.0
            )
            or (
                previous_posture in self._UPRIGHT_POSTURES
                if previous_posture in self._UPRIGHT_POSTURES
                else previous_angle < 50.0
            )
        )

        had_candidate_before = self._fall_candidate_time is not None
        fast_downward = (
            hip_v >= cfg.fast_velocity
            or torso_v >= cfg.fast_velocity
        )

        new_candidate = bool(
            prior_upright
            and (
                sudden
                or (
                    self._descent_count >= 2
                    and fast_downward
                    and descent_drop >= cfg.fall_drop_min * 0.35
                )
                or (
                    fast_downward
                    and descent_drop >= cfg.fall_drop_min * 0.70
                )
            )
        )

        if new_candidate and self._fall_candidate_time is None and not self._fall_confirmed:
            self._fall_candidate_time = ts
            self._fall_start_hip_y = (
                self._descent_start_hip_y
                if self._descent_start_hip_y is not None
                else (self._upright_baseline_hip_y if self._upright_baseline_hip_y is not None else previous.hip_y)
            )
            self._fall_start_torso_y = (
                self._descent_start_torso_y
                if self._descent_start_torso_y is not None
                else (self._upright_baseline_torso_y if self._upright_baseline_torso_y is not None else previous.torso_y)
            )
            self._lying_count = 0
            self._recovery_count = 0

        # Stable upright posture is an explicit recovery signal.
        # True upright recovery requires the torso to be physically upright (torso_angle < 35 deg).
        # A person on the floor with bent knees must NEVER be counted as upright sitting recovery!
        current_upright = (
            torso_angle < 35.0
            and (
                posture_label in self._UPRIGHT_POSTURES
                if posture_label is not None
                else True
            )
        )
        if current_upright:
            self._recovery_count += 1
        else:
            self._recovery_count = 0

        hip_returned_up = (
            self._fall_start_hip_y is not None
            and hip_y <= self._fall_start_hip_y + 0.05
        )

        recovery_ready = (
            current_upright
            and (
                self._recovery_count >= cfg.recovery_confirm_samples
                or hip_returned_up
            )
        )

        if self._fall_confirmed:
            if recovery_ready:
                self._clear_confirmed()
                status = "RECOVERY"
                reason = (
                    "Stable upright/sitting recovery detected; "
                    "fall-like event cleared."
                )
            else:
                status = "FALL_LIKE_EVENT"
                reason = (
                    "Fall-like event remains latched; "
                    "waiting for stable recovery or reset."
                )

        active_window = (
            self._fall_candidate_time is not None
            and ts - self._fall_candidate_time <= cfg.candidate_timeout_s
        )

        if (
            active_window
            and had_candidate_before
            and not self._fall_confirmed
            and recovery_ready
        ):
            self._clear_candidate()
            status = "RECOVERY"
            reason = (
                "Candidate cleared after stable return to an upright/sitting posture."
            )
            active_window = False

        if (
            self._fall_candidate_time is not None
            and not active_window
            and not self._fall_confirmed
        ):
            self._clear_candidate()
            active_window = False
            reason = "Fall candidate expired without sufficient confirmation evidence."

        hip_drop = (
            hip_y - self._fall_start_hip_y
            if active_window and self._fall_start_hip_y is not None
            else 0.0
        )
        torso_drop = (
            torso_y - self._fall_start_torso_y
            if active_window and self._fall_start_torso_y is not None
            else 0.0
        )
        has_drop = (
            hip_drop >= cfg.fall_drop_min
            or torso_drop >= cfg.fall_drop_min * 0.8
        )

        # Confirmation uses the stable posture label when available, or
        # geometric orientation and descent displacement as a fallback.
        # This allows falls onto a bed or floor with elevated/angled cameras
        # (where 2-D torso angle is around 35-55 deg, or knees are bent) to be confirmed reliably.
        lying_evidence = (
            posture_label == self._LYING_POSTURE
            or torso_angle >= cfg.lying_angle_deg
            or (
                torso_angle >= 38.0
                and has_drop
            )
            or (
                has_drop
                and (hip_y >= 0.48 or torso_y >= 0.40)
                and torso_angle >= 32.0
            )
        )

        if (
            active_window
            and not self._fall_confirmed
            and lying_evidence
            and has_drop
        ):
            self._lying_count += 1
            status = "POSSIBLE_FALL"
            reason = (
                "Descent recorded; sustained lying evidence is being checked."
            )
        elif active_window and not self._fall_confirmed:
            status = status if status != STATIONARY else "STATIONARY"
            reason = (
                "Fall candidate active; waiting for sustained lying evidence "
                "or recovery."
            )

        if (
            active_window
            and not self._fall_confirmed
            and self._lying_count >= cfg.lying_confirm_samples
            and has_drop
        ):
            self._fall_confirmed = True
            self._recovery_count = 0
            status = "FALL_LIKE_EVENT"
            reason = (
                "Upright-to-downward transition plus sustained lying evidence; "
                "review required."
            )

        if new_candidate and not self._fall_confirmed:
            if self._lying_count < cfg.lying_confirm_samples:
                reason = (
                    "Descent candidate detected; waiting for sustained lying "
                    "evidence or recovery."
                )

        self._last_posture_label = posture_label

        return MovementResult(
            True,
            hip_y,
            torso_y,
            hip_v,
            torso_v,
            hip_a,
            torso_a,
            sudden,
            status,
            reason,
            torso_angle,
            self._fall_candidate_time is not None and not self._fall_confirmed,
            self._fall_confirmed,
            hip_x_v,
            self.fall_state,
            hip_drop=round(hip_drop, 4) if active_window else None,
            torso_drop=round(torso_drop, 4) if active_window else None,
            confidence=round(conf, 3),
            confirmation_count=self._lying_count,
            confirmation_target=cfg.lying_confirm_samples,
        )
