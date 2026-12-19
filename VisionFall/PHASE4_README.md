# VisionFall Phase 4B — Movement Tracking and Fall-Like Event State

## What this phase provides

- Pure-Python `MovementTracker`, `MovementConfig`, and `MovementResult`.
- Timestamp-based hip-centre and torso-centre vertical movement.
- Horizontal hip-centre movement.
- A short rolling least-squares velocity window to reduce landmark jitter.
- Upward, downward, lateral, and stationary movement statuses.
- A fall-transition candidate based on prior upright evidence and a multi-sample descent (or a strong velocity/acceleration spike).
- Fall-like confirmation after temporal descent evidence plus sustained lying evidence. The stable posture label from the live camera can confirm lying even when a single 2-D torso-angle measurement is distorted by camera perspective. The event stays latched until stable sitting/standing recovery or manual reset.
- Fullscreen camera preview with aspect-ratio-preserving scaling.
- Synthetic webcam-free regression tests.

## Coordinate and timing conventions

MediaPipe normalized image coordinates are used consistently. Image Y increases
downward, so positive vertical velocity means downward movement and negative
velocity means upward movement. X velocity represents horizontal movement.

Velocities are normalized coordinate units per second. Actual timestamps are
used; FPS is not assumed. The rolling velocity estimate uses a 0.20-second
window by default. A separate adjacent-sample velocity and acceleration check
is retained for rapid-descent detection.

Missing/low-confidence landmarks, non-increasing timestamps, and large sample
gaps return `INSUFFICIENT_DATA` and reset the current tracking sequence. They
are never reported as stationary.

## Engineering defaults

| Setting | Default |
|---|---:|
| slow_velocity | 0.15 |
| fast_velocity | 0.60 |
| sudden_velocity | 1.00 |
| sudden_acceleration | 2.00 |
| visibility_min | 0.5 |
| max_gap_s | 0.25 |
| velocity_window_s | 0.20 |
| fall_drop_min | 0.10 |
| lying_angle_deg | 55 |
| lying_confirm_samples | 3 |
| candidate_timeout_s | 3.0 s |
| recovery_confirm_samples | 2 |

These are initial engineering values, not clinically validated thresholds.
They need to be evaluated with the actual camera position, lighting, and users.

## Run on Windows

From the project directory in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest tests -v
python scripts\06_movement_test.py
```

Use a recorded video instead of the webcam:

```powershell
python scripts\06_movement_test.py --video data\samples\clip.mp4
```

Press **F** to toggle fullscreen/windowed mode, **R** to reset movement
history, and **Q** or **ESC** to quit. Add `--windowed` to start windowed.

The fullscreen preview scales the camera frame to the display while preserving
the source aspect ratio. Letterboxing is used rather than stretching the body
skeleton.

## Interpreting the result

`FALL_LIKE_EVENT` is an algorithmic fall-like sequence requiring human review.
It is not a medical diagnosis, guaranteed fall detection, or emergency alarm.
A person who intentionally lies down quickly may still resemble a fall in 2-D
camera data. Camera angle, occlusion, lighting, body proportions, and pose
estimation errors can affect results.

A person already lying down at startup does not have a preceding upright-to-
descent transition and should not be confirmed as a new fall. Reset tracking
with **R** when beginning a new controlled test.

Webcam testing on the target Windows 11 laptop remains required. Passing
synthetic tests does not establish live fall-detection reliability.
