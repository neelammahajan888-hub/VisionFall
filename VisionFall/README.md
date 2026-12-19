# VisionFall — Phase 3 + Phase 4B Movement and Fall Detection

Windows 11 / Python 3.11 project. This release preserves the Phase 3 Classifier
Fix and adds the Phase 4 movement tracker. See `PHASE3_UPDATE_NOTES.md`,
`PHASE4_README.md`, and `PHASE5_EVENT_ALERTS_GUIDE.md`.

## Install dependencies

```powershell
python -m pip install -r requirements.txt
```

## Run automated tests (webcam not required)

```powershell
python -m pytest tests -v
```

## Run Phase 3 posture test

```powershell
python scripts\05_posture_test.py
```

## Run Phase 4 movement test

```powershell
python scripts\06_movement_test.py
```

The Phase 4 tracker reports timestamp-based movement and a fall-like sequence
that requires human review. This is an academic prototype, not a clinically
validated fall detector. Live testing on the target Windows laptop is required.


### Phase 4 live preview

Run `python scripts\06_movement_test.py` for a full-screen preview by default.
Press F to toggle full-screen/windowed, R to reset movement history, and Q/ESC
to quit. Add `--windowed` to start in a resizable window. A red
`FALL-LIKE EVENT - REVIEW REQUIRED` label is an algorithmic candidate requiring
human review; it is not a clinically validated fall alarm.
