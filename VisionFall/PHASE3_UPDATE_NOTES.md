# VisionFall Phase 3 update notes

This update stays within Phase 3. It does not add movement tracking or any fall-detection behavior.

## Changes

- Fixed the skeleton overlay to read landmarks from the raw MediaPipe result (`result_mp`).
- Reordered posture rules so clear bent-knee/hip-near-knee sitting evidence is checked before the torso-only lying rule. This helps a seated person who leans forward.
- Added a limited sitting fallback when ankle landmarks are unavailable: both knees must be visible and near hip height, and the torso must not be in the horizontal/lying range.
- Added regression tests for forward-leaning sitting and missing ankle landmarks.
- The posture preview starts full-screen by default and scales the camera image to fit the display without changing its aspect ratio. Press `F` to toggle windowed/full-screen.
- Press `R` to switch between the saved ROI and the entire captured frame. `--full-frame-roi` starts with full-frame ROI; `--windowed` starts windowed.
- Added optional `--width` and `--height` capture-resolution requests. The camera may ignore unsupported modes; the actual resolution is printed.

## Calibration and model files

The update does not include or overwrite the personal `config/camera_config.json` or `models/pose_landmarker_lite.task`. Copying this ZIP over an existing folder is not required; extract it into a new folder and then copy your local model and calibration JSON into that folder if you want to run it immediately.

## Verification in this build environment

- `python -m py_compile visionfall/*.py scripts/*.py`: passed.
- `python -m pytest tests/test_camera_config.py tests/test_posture_classifier.py -q`: 39 passed.
- Full `python -m pytest tests -q`: 40 passed, 3 failed because this build environment does not have MediaPipe installed and does not contain the local `.task` model. These are environment/model-presence checks, not classifier unit-test failures.
- The webcam, Windows full-screen behavior, and actual posture accuracy have not been tested on your laptop. Please verify those on Windows 11 before treating the update as successful in live use.


## Follow-up classifier correction (2026-11-01)

The user's live screenshots showed two false labels: a seated person was
reported as STANDING when the lower legs/ankles were outside the frame, and a
foreground arm coincided with a false SITTING result while ankle landmarks
were unavailable.

Changes in this follow-up:
- Removed the ankle-missing sitting fallback. Knee position alone is not
  sufficient evidence for SITTING because 2-D pose estimation can confuse
  foreground occluders with body joints.
- STANDING now requires visible ankle landmarks and a measurable straight-knee
  angle. A cropped lower body therefore returns UNKNOWN rather than a guessed
  STANDING label.
- BENDING also continues to require measurable straight-knee evidence.
- Added regression tests for ankle-missing seated/standing frames and the
  foreground-occlusion scenario.
- Existing camera calibration JSON and model file from the uploaded project
  were preserved unchanged.

Verification in this build environment:
- Camera configuration + posture classifier tests: 41 passed.
- Full test suite: 43 passed, 2 failed because MediaPipe is not installed in
  this build environment (`ModuleNotFoundError: mediapipe`). Webcam and live
  MediaPipe inference must still be checked on the user's Windows laptop.

Safety note: with missing ankle landmarks, this version intentionally reports
UNKNOWN. It cannot reliably distinguish sitting from standing using only the
upper-body landmarks available in those frames. Even with ankles visible,
a single 2-D webcam can be confused by severe occlusion or unusual camera
angles; this is a posture-classification prototype, not a validated fall alarm.
