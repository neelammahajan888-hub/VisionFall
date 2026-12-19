# VisionFall Fall Detection Pipeline Upgrade & Fix Report

## Overview

This upgrade addresses the core failure mode where staged falls onto a bed or floor failed to trigger the `FALL_CANDIDATE` and `FALL_LIKE_EVENT` states.

---

## 1. Root Causes Identified

### Root Cause 1: Tracking Discontinuity / Single-Frame Dropout Erasure
- In `MovementTracker.update`, whenever pose landmarks were missing (`None`), incomplete (`len <= 24`), or core shoulder/hip visibility dropped below 0.50 for even a single frame (33 ms), `self.reset()` was called immediately.
- `self.reset()` completely destroyed active fall candidates (`_fall_candidate_time = None`), confirmation streaks (`_lying_count = 0`), descent tracking, and latched fall alerts.
- During physical falls, rapid motion blur, turning, or landing on bedding frequently causes MediaPipe landmark visibility to dip for 1–2 frames. In the prior code, this wiped the entire state machine back to `NORMAL`.

### Root Cause 2: Lack of Upright History Buffer (1-Frame Memory)
- `prior_upright` was evaluated using ONLY the single immediately preceding frame (`self._last_posture_label` and `previous_angle < 50.0`).
- Real physical falls are continuous transitions taking 200–600 ms (6–18 frames).
- As the person tilts forward and descends, by the time peak downward velocity is reached, the frame immediately prior ($N-1$) is already tilted (torso angle > 50°) or `UNKNOWN`.
- The detector had zero memory that the person was standing upright 0.5–1.5 seconds prior. Consequently, `prior_upright` evaluated to `False` and candidate triggering was aborted.

### Root Cause 3: Premature Recovery Triggered by `posture_label is None`
- In `06_movement_test.py`, `posture_label` was passed as `None` whenever `PostureClassifier` returned `UNKNOWN`.
- In `MovementTracker.update`, recovery was checked via:
  ```python
  recovery_ready = current_upright and (posture_label is None or self._recovery_count >= cfg.recovery_confirm_samples)
  ```
- Because `posture_label is None`, `recovery_confirm_samples` was bypassed! On the very first frame where `torso_angle < 50.0`, `recovery_ready` triggered immediately.
- When landing on a bed, upper torso angle often settles around 45°–49° (due to pillows, mattress elevation, or camera perspective). With occluded ankles, posture was `UNKNOWN` (`posture_label = None`), so the candidate was immediately cancelled as a "recovery"!

### Root Cause 4: The Torso Drop Baseline Bug
- When a candidate was created:
  ```python
  self._fall_start_hip_y = self._descent_start_hip_y
  self._fall_start_torso_y = previous.torso_y  # BUG: only saved position from 1 frame prior!
  ```
- `_fall_start_torso_y` was saved as `previous.torso_y` (mid-fall), so subsequent `torso_drop` measured almost zero displacement from candidate declaration to landing.
- On bed falls where hips stay higher (mattress height) while torso drops down, both `hip_drop` and `torso_drop` failed to satisfy confirmation thresholds.

### Root Cause 5: Torso Inversion Calculation Bug (`abs(dy)`)
- `torso_angle` was calculated using `max(abs(dy), 1e-6)` where `dy = shoulder_y - hip_y`.
- When a person fell head-down (`shoulder_y > hip_y`, head closer to floor than hips), `abs(dy)` made the vector appear upright (e.g. 15°–25°), treating an inverted fallen person as standing!

### Root Cause 6: Ankle Occlusion Blocking Bed Fall Posture
- When falling onto a bed, ankles are typically occluded by mattress, duvet, or frame.
- `PostureClassifier` requires visible ankles for knee angles; without them, it fell back to `UNKNOWN` unless torso inclination was $\ge 60^\circ$.
- If torso inclination rested at 45°–55°, posture stayed `UNKNOWN` and `MovementTracker` fallback threshold ($55^\circ$) was not satisfied.

### Root Cause 7: Video Timestamp Jumps and HUD Color Ambiguity
- Video playback using `cv2.CAP_PROP_POS_MSEC` could produce 0 or irregular jumps exceeding `max_gap_s`.
- When `fall_candidate` was active and the person landed stationary, `movement.status` became `STATIONARY` (green), drawing the candidate banner in green, visually masking the alert.

### Root Cause 8: Fallen Person with Bent Knees Mislabeled as SITTING on Floor
- As shown in live camera testing (screenshot `media_1793563749754_d09da024.png`), when a person falls onto the floor or bed, their knees naturally bend on impact.
- `PostureClassifier` checks `knees_bent and hips_near_knees` as Rule 2 (before `LYING`). Because hips and knees are both on the floor, hips are near knee level and knees are bent, so it declared `POSTURE: SITTING (conf: 0.99)`!
- `MovementTracker` considered `SITTING` to be an upright recovery posture regardless of torso angle (`torso_angle = 44.9 deg`), clearing the candidate as soon as the person hit the floor!
- Furthermore, elevated cameras produce 2D torso angles around 35°–45° for physically horizontal bodies on the floor. Requiring `torso_angle >= 45.0` narrowly missed the 44.9° observed on the floor.
- **Fix**: Required `torso_angle < 35.0` for true upright recovery (so someone on the floor with bent knees is never treated as recovered), and expanded down-evidence confirmation to accept torso angle $\ge 38.0^\circ$ (or $\ge 32.0^\circ$ when deep in the bottom half of the frame with large vertical displacement).

---

## 2. Changes Made

1. **Decoupled Landmark Dropouts from Fall State Machine (`visionfall/movement_tracker.py`)**:
   - Single-frame missing/low-visibility landmarks clear velocity history for velocity calculation but preserve active `_fall_candidate_time`, `_lying_count`, and `_fall_confirmed` within `candidate_timeout_s`.
   - `_invalid()` now retains the true `fall_candidate`, `fall_confirmed`, and `fall_state`.

2. **Added Recent Upright History Buffer**:
   - Tracks `_recent_upright_time` whenever the person is standing/sitting or has an upright torso (< 35°).
   - `prior_upright` evaluates `True` if the person was upright at any point in the preceding 2.0 seconds.
   - Captures `_upright_baseline_hip_y` and `_upright_baseline_torso_y` during stable upright posture.

3. **Fixed Torso Drop Baseline**:
   - `_fall_start_torso_y` is initialized from `_descent_start_torso_y` / `_upright_baseline_torso_y`, accurately reflecting total vertical descent.
   - Descent run and candidate detection track both hip and torso downward motion.

4. **Robust Orientation Calculation**:
   - When `dy <= 0` (head level with or lower than hips), `torso_angle` is fixed at $90^\circ$ (horizontal/inverted), eliminating the inverted upright bug.

5. **Fixed False Recovery & Reinforced Confirmation**:
   - Recovery now requires true upright posture (< 35° or verified `STANDING`/`SITTING`) and physical upward hip recovery or sustained consecutive recovery frames.
   - Bed fall confirmation accepts significant vertical drop + stationary state + torso angle $\ge 45^\circ$, even when ankles are occluded.

6. **Comprehensive Diagnostic HUD Overlay (`scripts/06_movement_test.py`)**:
   - High-contrast semi-transparent HUD overlay.
   - Distinct alert banners: Prominent Red for `FALL-LIKE EVENT`, Amber for `FALL CANDIDATE: ACTIVE (count/target)`, Green for `NORMAL`.
   - Real-time display of:
     - Posture & confidence
     - Fall state & movement status
     - Hip position & torso position
     - Hip velocity & torso velocity
     - Hip acceleration & torso acceleration
     - Torso angle
     - Vertical displacement (hip drop and torso drop)
     - Confirmation counter (`_lying_count` / target)
     - Landmark tracking confidence & FPS
     - Transition reason log

7. **Smoothed Video Playback**:
   - Robust frame interval fallback when container metadata or `POS_MSEC` is erratic.
   - Controlled frame pacing for video review.

---

## 3. Verification & Test Results

- All 115 test cases in the test suite pass (110 existing + 5 new regression tests):
  - `tests/test_camera_config.py` (15/15 passed)
  - `tests/test_movement_tracker.py` (68/68 passed)
  - `tests/test_posture_classifier.py` (28/28 passed)
  - `tests/test_smoke.py` (4/4 passed)
- Full Python compilation checks passed across all scripts and packages.
