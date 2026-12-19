"""VisionFall - Phase 3: rule-based human posture classification.

Pure-Python core: this module imports NEITHER cv2 NOR mediapipe, so it can
be unit-tested anywhere (CI, headless machines) and reused by later phases
(fall detection, backend) without dragging the camera stack along.

Design (viva summary)
---------------------
Input : 33 MediaPipe pose landmarks (normalized 0..1 coordinates plus a
        visibility score each), for ONE frame.
Output: a FrameClassification with a raw label, a smoothed label and a
        confidence proxy.

Geometry used per frame (all in normalized image coordinates):
  * torso vector        = hip midpoint - shoulder midpoint
  * torso inclination   = angle of the torso vector away from VERTICAL
                          (0 deg = perfectly upright, 90 deg = horizontal)
  * knee angle          = interior angle at each knee (hip-knee-ankle);
                          ~180 deg = straight leg, ~90 deg = bent. Both
                          ankles are required; without them, leg posture is
                          unknown rather than guessed from a possibly
                          occluded 2-D knee position.
  * hip-knee proximity  = vertical distance between hip and knee midpoints,
                          expressed as a fraction of torso length (person-
                          scale normalization, same idea as Phase 2)

Decision rules, in priority order (thresholds are named constants below and
can be overridden via the constructor for threshold-tuning experiments):

  1. VISIBILITY GATE   if the two shoulders + two hips are not all visible
                       (visibility >= VIS_MIN) -> UNKNOWN. A partly hidden
                       body must never be guessed.
  2. SITTING           both knee angles are available and bent, with hips
                       near knee level (ankle landmarks are required).
  3. LYING             torso inclination >= LYING_TORSO_ANGLE, unless sitting
                       evidence above is complete.
  4. BENDING           torso inclined, legs straight, knees below hips.
  5. STANDING          upright torso, knees below hips, and straight-leg
                       evidence from visible ankles. Missing ankles => UNKNOWN.
  6. otherwise         UNKNOWN

Temporal smoothing (PostureSmoother): a label only becomes the STABLE label
after it has been observed on MIN_CONSECUTIVE consecutive frames
(LYING_CONSECUTIVE for LYING - explicitly preventing "lying" from a single
noisy frame). Invalid frames never update the smoother.

Confidence is an honest PROXY, not a probability: the mean visibility of the
landmarks the decision relied on, penalized when a measurement sits close to
a decision threshold (margin penalty). It is displayed to the operator and
logged; it is NOT a calibrated probability.

This module classifies posture ONLY. Fall detection (Phase 6) is a separate
concern and must never be inferred from these labels alone.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "STANDING", "SITTING", "BENDING", "LYING", "UNKNOWN",
    "PostureClassifier", "PostureSmoother", "FrameClassification",
]

# Labels (public constants - later phases import these instead of strings)
STANDING = "STANDING"
SITTING = "SITTING"
BENDING = "BENDING"
LYING = "LYING"
UNKNOWN = "UNKNOWN"

# ---------------------------------------------------------------------------
# Named thresholds (degrees / normalized fractions). Override via constructor.
# ---------------------------------------------------------------------------
VIS_MIN = 0.5                  # minimum landmark visibility to trust a point
LYING_TORSO_ANGLE = 60.0       # deg from vertical: at/over this -> lying
STANDING_TORSO_ANGLE = 30.0    # deg from vertical: under this -> upright-ish
SIT_KNEE_ANGLE_MAX = 140.0     # deg: knee bent at/below this
STRAIGHT_KNEE_ANGLE_MIN = 150.0  # deg: knee considered straight
HIP_KNEE_NEAR_FACTOR = 0.35    # hips within this x torso_len of knee height
KNEE_BELOW_FACTOR = 0.40       # knees below hips by at least this x torso_len
MIN_TORSO_LEN = 0.02           # normalized; smaller -> degenerate detection
MARGIN_PENALTY = 0.25          # confidence penalty near a decision boundary
MARGIN_NEAR = 0.10             # "near a boundary" width (in the unit used)

# MediaPipe pose landmark indices used here
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28


# ---------------------------------------------------------------------------
# Landmark access helpers (accept dicts OR objects with x/y/visibility)
# ---------------------------------------------------------------------------
def _get(landmark: Any, attr: str) -> float:
    """Read x/y/visibility from a dict-like or attribute-like landmark."""
    if isinstance(landmark, dict):
        return float(landmark[attr])
    return float(getattr(landmark, attr))


def _valid_numbers(*values: float) -> bool:
    """True only if every value is a finite number (rejects NaN/inf)."""
    return all(math.isfinite(v) for v in values)


# ---------------------------------------------------------------------------
# Geometry helpers (pure functions - unit-testable in isolation)
# ---------------------------------------------------------------------------
def midpoint(a: Tuple[float, float], b: Tuple[float, float]) -> Tuple[float, float]:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def torso_inclination_deg(
    shoulder_mid: Tuple[float, float], hip_mid: Tuple[float, float]
) -> float:
    """Angle of the torso vector away from the vertical axis, in degrees.

    Image y grows DOWNWARD, so an upright person has hip_mid.y well below
    (larger than) shoulder_mid.y -> dy > 0. If dy <= 0 the person is
    inverted or horizontal, which is >= 90 deg.
    """
    dx = hip_mid[0] - shoulder_mid[0]
    dy = hip_mid[1] - shoulder_mid[1]
    return math.degrees(math.atan2(abs(dx), max(dy, 1e-9)))


def joint_angle_deg(
    a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]
) -> float:
    """Interior angle (degrees) at joint b, formed by segments a-b and c-b."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return float("nan")
    cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos))


# ---------------------------------------------------------------------------
# Per-frame result container
# ---------------------------------------------------------------------------
@dataclass
class FrameClassification:
    """Result of classifying one frame."""

    raw_label: str                 # label from this frame's geometry alone
    smoothed_label: str            # stable label after temporal smoothing
    confidence: float              # visibility/margin proxy in [0, 1]
    valid: bool                    # False when input landmarks were unusable
    reason: str                    # human-readable explanation of the decision
    features: Dict[str, Optional[float]] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """The label later phases should display: the smoothed one."""
        return self.smoothed_label


# ---------------------------------------------------------------------------
# The classifier
# ---------------------------------------------------------------------------
class PostureClassifier:
    """Rule-based five-state posture classifier with temporal smoothing."""

    def __init__(
        self,
        vis_min: float = VIS_MIN,
        lying_angle: float = LYING_TORSO_ANGLE,
        standing_angle: float = STANDING_TORSO_ANGLE,
        sit_knee_max: float = SIT_KNEE_ANGLE_MAX,
        straight_knee_min: float = STRAIGHT_KNEE_ANGLE_MIN,
        hip_knee_near: float = HIP_KNEE_NEAR_FACTOR,
        knee_below: float = KNEE_BELOW_FACTOR,
        smoother: Optional[PostureSmoother] = None,
    ) -> None:
        if smoother is None:
            smoother = PostureSmoother()
        self.vis_min = vis_min
        self.lying_angle = lying_angle
        self.standing_angle = standing_angle
        self.sit_knee_max = sit_knee_max
        self.straight_knee_min = straight_knee_min
        self.hip_knee_near = hip_knee_near
        self.knee_below = knee_below
        self.smoother = smoother

    # ------------------------------------------------------------------
    def classify(self, landmarks: Optional[Sequence[Any]]) -> FrameClassification:
        """Classify one frame of 33 pose landmarks (smoothed)."""
        feats, err = self._extract_features(landmarks)
        if err is not None:
            # Invalid input: report UNKNOWN but DO NOT touch the smoother -
            # one dropped frame must not flip the stable state.
            return FrameClassification(
                raw_label=UNKNOWN, smoothed_label=self.smoother.stable,
                confidence=0.0, valid=False, reason=err,
                features=feats,
            )

        raw, reason = self._decide(feats)
        confidence = self._confidence(feats, raw)

        smoothed = self.smoother.update(raw)
        return FrameClassification(
            raw_label=raw, smoothed_label=smoothed, confidence=confidence,
            valid=True, reason=reason, features=feats,
        )

    # ------------------------------------------------------------------
    def _extract_features(
        self, landmarks: Optional[Sequence[Any]]
    ) -> Tuple[Dict[str, Optional[float]], Optional[str]]:
        """Return (features, error). error is None when features are usable."""
        if landmarks is None:
            return {}, "no landmarks (None)"
        if not isinstance(landmarks, (list, tuple)):
            return {}, "landmarks must be a sequence"
        if len(landmarks) < 29:
            return {"n_landmarks": len(landmarks)}, (
                f"expected >= 29 landmarks, got {len(landmarks)}")

        def pt(idx: int) -> Optional[Tuple[float, float]]:
            lm = landmarks[idx]
            x, y, v = _get(lm, "x"), _get(lm, "y"), _get(lm, "visibility")
            if not _valid_numbers(x, y, v):
                return None
            if v < self.vis_min:
                return None
            return (x, y)

        ls, rs = pt(L_SHOULDER), pt(R_SHOULDER)
        lh, rh = pt(L_HIP), pt(R_HIP)
        lk, rk = pt(L_KNEE), pt(R_KNEE)
        la, ra = pt(L_ANKLE), pt(R_ANKLE)

        feats: Dict[str, Optional[float]] = {
            "shoulders_visible": ls is not None and rs is not None,
            "hips_visible": lh is not None and rh is not None,
            "knees_visible": lk is not None and rk is not None,
            "ankles_visible": la is not None and ra is not None,
        }

        # VISIBILITY GATE: core points must all be present.
        if ls is None or rs is None or lh is None or rh is None:
            return feats, ("core landmarks (both shoulders and both hips) "
                           "below visibility threshold")

        shoulder_mid = midpoint(ls, rs)
        hip_mid = midpoint(lh, rh)
        torso_len = math.hypot(hip_mid[0] - shoulder_mid[0],
                               hip_mid[1] - shoulder_mid[1])
        if torso_len < MIN_TORSO_LEN:
            return feats, f"degenerate torso length ({torso_len:.4f})"

        inclination = torso_inclination_deg(shoulder_mid, hip_mid)

        knee_angle: Optional[float] = None
        if lk and rk and la and ra:
            knee_angle = (joint_angle_deg(lh, lk, la)
                          + joint_angle_deg(rh, rk, ra)) / 2.0
            if not _valid_numbers(knee_angle):
                knee_angle = None

        # vertical hip->knee distance as a fraction of torso length
        if lk and rk:
            hip_knee_drop = (midpoint(lk, rk)[1] - hip_mid[1]) / torso_len
        else:
            hip_knee_drop = None

        # Torso inclination alone is unreliable with an elevated/angled camera:
        # a person can be physically horizontal while the shoulder-to-hip vector
        # remains close to vertical in the image. When both ankles are visible,
        # use the full shoulder-to-ankle body axis as a second geometric cue.
        body_axis_inclination: Optional[float] = None
        if la and ra:
            ankle_mid = midpoint(la, ra)
            body_axis_inclination = math.degrees(math.atan2(
                abs(ankle_mid[0] - shoulder_mid[0]),
                max(abs(ankle_mid[1] - shoulder_mid[1]), 1e-9),
            ))

        feats.update({
            "torso_len": round(torso_len, 4),
            "torso_inclination_deg": round(inclination, 1),
            "body_axis_inclination_deg": (
                None if body_axis_inclination is None else round(body_axis_inclination, 1)
            ),
            "knee_angle_deg": None if knee_angle is None else round(knee_angle, 1),
            "hip_knee_drop": None if hip_knee_drop is None else round(hip_knee_drop, 3),
        })
        return feats, None

    # ------------------------------------------------------------------
    def _decide(
        self, feats: Dict[str, Optional[float]]
    ) -> Tuple[str, str]:
        """Apply the rule priority; returns (label, reason)."""
        incl = feats["torso_inclination_deg"]
        body_axis = feats["body_axis_inclination_deg"]
        knee = feats["knee_angle_deg"]
        drop = feats["hip_knee_drop"]
        assert incl is not None   # guaranteed by _extract_features

        knees_below = drop is not None and drop > self.knee_below
        legs_straight = knee is not None and knee >= self.straight_knee_min
        knees_bent = knee is not None and knee <= self.sit_knee_max
        hips_near_knees = drop is not None and abs(drop) <= self.hip_knee_near

        # SITTING is evaluated before LYING. A seated person can lean forward
        # enough to cross the torso-angle threshold; bent knees plus hips near
        # knee height are stronger evidence of sitting than torso angle alone.
        if knees_bent and hips_near_knees:
            return SITTING, (f"bent knees ({knee:.0f} deg) and hips near knee "
                             f"level (drop {drop:.2f}); sitting takes priority "
                             "over torso lean")

        # Do not infer SITTING from knee position alone when ankle landmarks
        # are absent. A foreground arm or another occluder can be mistaken for
        # knees by a 2-D pose model. Requiring knee-angle evidence avoids the
        # false SITTING seen in the Phase 3 hand-across-frame test.
        # LYING: torso inclination is the primary cue, but an angled/elevated
        # camera can compress the shoulder-to-hip angle. When ankle landmarks
        # are available, the full shoulder-to-ankle body axis supplies an
        # independent orientation cue. Both cues use the same configurable
        # threshold so callers can still tune the classifier consistently.
        if incl >= self.lying_angle:
            return LYING, f"torso inclination {incl:.0f} deg >= {self.lying_angle:.0f}"
        if body_axis is not None and body_axis >= self.lying_angle:
            return LYING, (
                f"body axis inclination {body_axis:.0f} deg >= "
                f"{self.lying_angle:.0f}; torso angle alone may be distorted by camera perspective"
            )

        # BENDING (torso inclined, legs straight, knees below hips)
        if incl >= self.standing_angle and legs_straight and knees_below:
            return BENDING, (f"torso {incl:.0f} deg with straight legs "
                             f"(knee {knee:.0f} deg)")

        # Rule 5: STANDING (upright torso, knees clearly below hips)
        if incl < self.standing_angle and knees_below and legs_straight:
            return STANDING, (f"upright torso ({incl:.0f} deg), straight knees "
                              f"({knee:.0f} deg), knees below hips "
                              f"(drop {drop:.2f})")

        # Missing ankles mean neither straight-leg STANDING/BENDING nor
        # bent-knee SITTING can be established reliably from this 2-D view.
        if knee is None:
            return UNKNOWN, ("ankle landmarks unavailable; cannot verify knee "
                             "angles safely (avoid guessing from possible occlusion)")

        # Rule 6: anything ambiguous
        return UNKNOWN, ("posture ambiguous with available landmarks "
                         f"(incl {incl:.0f} deg, knee {knee:.0f} deg, "
                         f"drop {'n/a' if drop is None else f'{drop:.2f}'})")

    # ------------------------------------------------------------------
    def _confidence(self, feats: Dict[str, Optional[float]], label: str) -> float:
        """Visibility/margin proxy in [0, 1]. NOT a calibrated probability.

        Base: mean visibility of the landmark groups the decision used.
        Penalized when a measurement lies within MARGIN_NEAR of a threshold,
        because such decisions are the ones most likely to flip between
        frames.
        """
        vis_values: List[float] = []
        for group in (("shoulders_visible", "hips_visible"),
                      ("knees_visible",), ("ankles_visible",)):
            if all(feats.get(g) for g in group):
                vis_values.append(1.0)
            elif any(feats.get(g) for g in group):
                vis_values.append(0.75)
            else:
                vis_values.append(0.4)
        conf = sum(vis_values) / len(vis_values)

        incl = feats["torso_inclination_deg"] or 0.0
        near = [abs(incl - self.lying_angle) <= MARGIN_NEAR * 100 / 90,
                abs(incl - self.standing_angle) <= MARGIN_NEAR * 100 / 90]
        knee, drop = feats["knee_angle_deg"], feats["hip_knee_drop"]
        if knee is not None:
            near.append(abs(knee - self.sit_knee_max) <= 10.0)
            near.append(abs(knee - self.straight_knee_min) <= 10.0)
        if any(near):
            conf -= MARGIN_PENALTY

        return round(max(0.0, min(0.99, conf)), 3)


# ---------------------------------------------------------------------------
# Temporal smoothing
# ---------------------------------------------------------------------------
class PostureSmoother:
    """Consecutive-frame hysteresis for posture labels.

    A candidate label replaces the stable label only after it has been seen
    on `min_consecutive` consecutive frames (LYING needs
    `lying_consecutive`, so a single noisy frame can never report LYING).
    """

    def __init__(
        self,
        min_consecutive: int = 2,
        lying_consecutive: int = 3,
        history_len: int = 16,
    ) -> None:
        if min_consecutive < 1 or lying_consecutive < 1:
            raise ValueError("consecutive requirements must be >= 1")
        self.min_consecutive = min_consecutive
        self.lying_consecutive = max(lying_consecutive, min_consecutive)
        self.stable: str = UNKNOWN
        self._candidate: str = UNKNOWN
        self._streak: int = 0
        self.history: deque = deque(maxlen=history_len)

    def update(self, label: str) -> str:
        """Feed one raw label; returns the (possibly unchanged) stable label."""
        self.history.append(label)

        if label == self.stable:
            self._candidate, self._streak = label, 0
            return self.stable

        if label == self._candidate:
            self._streak += 1
        else:
            self._candidate, self._streak = label, 1

        required = (self.lying_consecutive if label == LYING
                    else self.min_consecutive)
        if self._streak >= required:
            self.stable = label
            self._streak = 0
        return self.stable

    def reset(self) -> None:
        """Clear all temporal state (e.g. after a camera restart)."""
        self.stable = UNKNOWN
        self._candidate, self._streak = UNKNOWN, 0
        self.history.clear()
