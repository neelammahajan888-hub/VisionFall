# VisionFall Phase 5: Fall Event Management & Alerts Guide

## Overview

Phase 4 provided robust movement and fall candidate confirmation:
> *"Did a fall-like event occur?"*

Phase 5 implements the complete event management, persistence, and alert handling lifecycle:
> *"What should VisionFall do after a confirmed fall?"*

---

## Architecture

```
Camera Frame
     ↓
MediaPipe Pose Landmarker
     ↓
Phase 3 Posture Classification (STANDING, SITTING, BENDING, LYING)
     ↓
Phase 4 Temporal Movement & Fall Detection
     ↓
CONFIRMED FALL-LIKE EVENT
     ↓
Phase 5 Fall Event Manager (visionfall/fall_event_manager.py)
 ├── 1. SQLite Storage (data/fall_events.db)
 ├── 2. Non-blocking Audible Alarm (data/alarm.wav via AlertManager)
 ├── 3. Visual HUD Indicators (Alarm state, active event, history)
 └── 4. Lifecycle Management (Acknowledge / Resolve / Reset)
```

---

## Key Components

### 1. Fall Event Manager (`visionfall/fall_event_manager.py`)
- **Event ID Generation**: Sequentially numbered (`FALL-0001`, `FALL-0002`, ...) persisted across system restarts.
- **Duplicate Prevention**: If a person stays down on the bed or floor for seconds or minutes, VisionFall will **NOT** create duplicate events every frame. Exactly **one** event is created for the occurrence.
- **Metrics Logged**:
  - `id`: Unique event string (`FALL-XXXX`)
  - `timestamp`: Readable date/time string
  - `event_type`: `FALL-LIKE EVENT`
  - `posture`: Classified posture (e.g., `LYING`, `SITTING`)
  - `confidence`: Confidence score
  - `status`: `NEW` → `ACKNOWLEDGED` → `RESOLVED`
  - `hip_y`, `torso_y`, `hip_drop`, `torso_drop`, `torso_angle`: Geometric fall telemetry
  - `created_at`, `acknowledged_at`, `resolved_at`: ISO 8601 timestamps

### 2. SQLite Database (`data/fall_events.db`)
- Created automatically on first run.
- Zero-configuration, serverless, resilient persistence.
- Table schema:
```sql
CREATE TABLE IF NOT EXISTS fall_events (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    posture TEXT,
    confidence REAL,
    status TEXT NOT NULL,
    hip_y REAL,
    torso_y REAL,
    hip_drop REAL,
    torso_drop REAL,
    torso_angle REAL,
    created_at TEXT NOT NULL,
    acknowledged_at TEXT,
    resolved_at TEXT
);
```

### 3. Non-blocking Audible Alarm (`visionfall/alert_manager.py` & `data/alarm.wav`)
- Uses Windows native asynchronous audio playback (`winsound.PlaySound` with `SND_ASYNC | SND_LOOP`).
- Completely non-blocking: camera processing and pose detection maintain full frame rate (~30+ FPS).
- Graceful degradation: if audio file is missing or audio hardware fails, it records the event without crashing and warns the operator on the HUD.

### 4. Visual HUD
- **Alarm Indicator**:
  - `ALARM: ACTIVE` (Bright Red, sounding)
  - `ALARM: MUTED` (Amber, muted upon operator acknowledgement)
  - `ALARM: OFF` (Green, idle or resolved)
- **Active Event Banner**: Shows current Event ID, Status (`NEW` / `ACKNOWLEDGED` / `RESOLVED`), and Time.
- **Recent Events Log**: Displays the last 3 events recorded in SQLite.
- **Controls Reference**: Always visible at bottom of HUD panel.

---

## Interactive Hotkey Controls

| Key | Action | Description |
|---|---|---|
| **A / a** | **Acknowledge** | Changes status `NEW` → `ACKNOWLEDGED`. Mutes audible alarm immediately while keeping the event recorded. |
| **E / e** | **Resolve** | Changes status `ACKNOWLEDGED` → `RESOLVED`. Logs resolution timestamp and stops any remaining alarm. |
| **R / r** | **Reset** | Resets tracking state, posture history, and alert manager so a subsequent fall can trigger `FALL-0002`. Historical database records are preserved. |
| **F / f** | **Fullscreen** | Toggles between fullscreen display and standard resizable window. |
| **Q / ESC**| **Quit** | Stops alarm and cleanly exits application. |

---

## Running the Application

### 1. Run Live Fall Tracking & Alert Management
```powershell
python scripts/06_movement_test.py --windowed
```
*(Omit `--windowed` to run full-screen)*

### 2. View Logged Events & Test Alarm Audio
```powershell
# View recent events table
python scripts/07_view_events.py

# Test audible alarm for 3 seconds
python scripts/07_view_events.py --test-alarm

# Clear database records
python scripts/07_view_events.py --clear
```

### 3. Run Automated Tests
```powershell
python -m pytest -v
```
All 130 tests pass cleanly across Phase 1, Phase 2, Phase 3, Phase 4, and Phase 5 modules.
