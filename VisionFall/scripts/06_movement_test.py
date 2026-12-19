"""VisionFall Phase 5 live/video movement tracker and fall event management demo.

Features:
- Real-time pose landmark detection and posture classification.
- Phase 4 temporal fall detection and candidate confirmation.
- Phase 5 fall event management, SQLite persistence, and non-blocking audible alarm.
- Hotkeys:
    A / a: Acknowledge active fall event (mutes alarm, retains record).
    E / e: Resolve active fall event.
    R / r: Reset fall state and alert lifecycle to monitor for new falls.
    F / f: Toggle full-screen display.
    Q / ESC: Exit application.
"""
from __future__ import annotations
import argparse
import sys
import time
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visionfall.camera_config import CameraConfig, ConfigError, find_config, load_config
from visionfall.posture_classifier import PostureClassifier, UNKNOWN
from visionfall.movement_tracker import (
    MovementTracker, INSUFFICIENT_DATA, SUDDEN_DOWN_CANDIDATE,
    FAST_DOWN, SLOW_DOWN, STATIONARY,
)
from visionfall.alert_manager import AlertManager, ALARM_ACTIVE, ALARM_MUTED, ALARM_OFF
from visionfall.fall_event_manager import (
    FallEventManager, FallEvent,
    EVENT_STATUS_NEW, EVENT_STATUS_ACKNOWLEDGED, EVENT_STATUS_RESOLVED,
)

MODEL_PATH = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"
EDGES = [(11, 12), (11, 23), (12, 24), (23, 24),
         (11, 13), (13, 15), (12, 14), (14, 16),
         (23, 25), (25, 27), (24, 26), (26, 28),
         (0, 11), (0, 12)]
STATUS_COLORS = {
    INSUFFICIENT_DATA: (160, 160, 160),
    SUDDEN_DOWN_CANDIDATE: (0, 0, 255),
    FAST_DOWN: (0, 140, 255),
    SLOW_DOWN: (0, 220, 255),
    STATIONARY: (0, 200, 0),
    "FALL_LIKE_EVENT": (0, 0, 255),
    "POSSIBLE_FALL": (0, 0, 255),
    "MOVING_UP": (255, 180, 0),
    "MOVING_LATERALLY": (255, 220, 0),
    "RECOVERY": (0, 200, 0),
}

def load_calibration(config_arg: Optional[str]) -> Tuple[Optional[CameraConfig], Path]:
    path = find_config(config_arg)
    if not path.is_file():
        print(f"No calibration at {path}; using camera 0 and full frame.")
        return None, path
    try:
        cfg = load_config(path)
        print(f"Calibration loaded: camera {cfg.camera_index}, ROI "
              f"({cfg.roi_x}, {cfg.roi_y}) {cfg.roi_width}x{cfg.roi_height}")
        return cfg, path
    except ConfigError as exc:
        print(f"WARNING: invalid calibration ignored: {exc}")
        return None, path

def clip_roi(cfg: CameraConfig, width: int, height: int):
    return (max(0, cfg.roi_x), max(0, cfg.roi_y),
            min(width, cfg.roi_x + cfg.roi_width),
            min(height, cfg.roi_y + cfg.roi_height))

def fmt(value):
    return "--" if value is None else f"{value:+.3f}"

def get_screen_size():
    """Return the primary display size, with a safe fallback."""
    if sys.platform == "win32":
        try:
            import ctypes
            user32 = ctypes.windll.user32
            return (int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1)))
        except Exception:
            pass
    try:
        return (int(cv2.getWindowImageRect("VisionFall - Phase 5 Event Management")[2]),
                int(cv2.getWindowImageRect("VisionFall - Phase 5 Event Management")[3]))
    except Exception:
        return (1280, 720)


def fit_frame_to_screen(frame, screen_size):
    """Resize without distortion and letterbox to the available display size."""
    screen_w, screen_h = screen_size
    if frame is None or screen_w <= 0 or screen_h <= 0:
        return frame
    frame_h, frame_w = frame.shape[:2]
    scale = min(screen_w / frame_w, screen_h / frame_h)
    new_w = max(1, int(round(frame_w * scale)))
    new_h = max(1, int(round(frame_h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((screen_h, screen_w, 3), dtype=frame.dtype)
    x = (screen_w - new_w) // 2
    y = (screen_h - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas


def draw_overlay(frame, raw_result, posture, movement, roi_box, fps, event_manager: Optional[FallEventManager] = None):
    h, w = frame.shape[:2]
    if raw_result and raw_result.pose_landmarks:
        lms = raw_result.pose_landmarks[0]
        for a, b in EDGES:
            if lms[a].visibility >= 0.5 and lms[b].visibility >= 0.5:
                cv2.line(frame, (int(lms[a].x*w), int(lms[a].y*h)),
                         (int(lms[b].x*w), int(lms[b].y*h)), (0, 220, 0), 2)
        for idx in (11, 12, 23, 24):
            lm = lms[idx]
            cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 7, (255, 0, 255), -1)
    if roi_box:
        cv2.rectangle(frame, roi_box[:2], roi_box[2:], (0, 255, 255), 2)

    # Semi-transparent HUD overlay panel for clear contrast on any background
    overlay = frame.copy()
    panel_w = min(w, 660)
    panel_h = min(h, 450)
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    # Prominent Fall Status Header
    is_fall_active = movement.fall_confirmed or (event_manager and event_manager.active_event and event_manager.active_event.status != EVENT_STATUS_RESOLVED)
    if is_fall_active:
        header_text = "FALL-LIKE EVENT - REVIEW REQUIRED"
        header_color = (0, 0, 255)  # Bright Red
        header_scale = 0.70
    elif movement.fall_candidate:
        header_text = f"FALL CANDIDATE: ACTIVE ({movement.confirmation_count}/{movement.confirmation_target})"
        header_color = (0, 140, 255)  # Amber / Orange
        header_scale = 0.65
    else:
        header_text = "FALL STATUS: NORMAL"
        header_color = (0, 200, 0)  # Green
        header_scale = 0.65

    # Status box
    cv2.rectangle(frame, (8, 8), (panel_w - 8, 38), header_color, 2)
    cv2.putText(frame, header_text, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, header_scale, header_color, 2, cv2.LINE_AA)

    # Phase 5 Alert Status & Active Event Banner
    y = 58
    if event_manager:
        alm_status = event_manager.alert_manager.status
        if alm_status == ALARM_ACTIVE:
            alm_text = "ALARM: ACTIVE"
            alm_color = (0, 0, 255)
        elif alm_status == ALARM_MUTED:
            alm_text = "ALARM: MUTED"
            alm_color = (0, 220, 255)
        else:
            alm_text = "ALARM: OFF"
            alm_color = (0, 200, 0)

        active_ev = event_manager.active_event
        if active_ev:
            ev_line = f"{alm_text}  |  EVENT: {active_ev.id} [{active_ev.status}]  Time: {active_ev.time_str}"
        else:
            ev_line = f"{alm_text}  |  EVENT: None"

        cv2.putText(frame, ev_line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, alm_color, 2 if alm_status == ALARM_ACTIVE else 1, cv2.LINE_AA)
        y += 22

        if event_manager.alert_manager.last_error:
            cv2.putText(frame, f"Audio Note: {event_manager.alert_manager.last_error}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 165, 255), 1, cv2.LINE_AA)
            y += 18

    posture_label = posture.label if posture.valid else UNKNOWN
    posture_color = (0, 220, 0) if posture_label != UNKNOWN else (160, 160, 160)
    movement_color = STATUS_COLORS.get(movement.status, (255, 255, 255))

    rows = [
        (f"POSTURE: {posture_label} (conf: {posture.confidence:.2f})", posture_color, 0.52),
        (f"FALL STATE: {movement.fall_state}   MOVEMENT: {movement.status}", movement_color, 0.48),
        (f"hip pos y: {fmt(movement.hip_y)}   torso pos y: {fmt(movement.torso_y)}", (255, 255, 255), 0.42),
        (f"hip vel: {fmt(movement.hip_velocity)}   torso vel: {fmt(movement.torso_velocity)} frame-h/s", (255, 255, 255), 0.42),
        (f"hip accel: {fmt(movement.hip_acceleration)}   torso accel: {fmt(movement.torso_acceleration)} frame-h/s^2", (255, 255, 255), 0.40),
        (f"horizontal vel: {fmt(movement.hip_horizontal_velocity)} frame-w/s", (255, 255, 255), 0.40),
        (f"torso angle: {movement.torso_angle_deg:.1f} deg" if movement.torso_angle_deg is not None else "torso angle: --", (0, 255, 255), 0.44),
        (f"displacement: hip drop {fmt(movement.hip_drop)} | torso drop {fmt(movement.torso_drop)}", (255, 220, 100), 0.42),
        (f"confirmation counter: {movement.confirmation_count} / {movement.confirmation_target}", (0, 140, 255) if movement.fall_candidate else (200, 200, 200), 0.42),
        (f"tracking valid: {movement.valid} (conf: {movement.confidence:.2f})   FPS: {fps:.1f}", (255, 255, 0), 0.42),
        (f"reason: {movement.reason[:75]}", (210, 210, 210), 0.36),
    ]

    for text, c, scale in rows:
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, c, 1, cv2.LINE_AA)
        y += 22

    # Recent Event History (Phase 5)
    if event_manager and y < panel_h - 40:
        recent = event_manager.get_recent_events(limit=3)
        if recent:
            y += 4
            cv2.line(frame, (12, y), (panel_w - 12, y), (70, 70, 70), 1)
            y += 14
            cv2.putText(frame, "RECENT EVENTS (DB):", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 255), 1, cv2.LINE_AA)
            y += 16
            for ev in recent:
                ev_str = f" - {ev.id} {ev.time_str} {ev.posture or 'N/A'} [{ev.status}]"
                st_color = (0, 0, 255) if ev.status == EVENT_STATUS_NEW else ((0, 220, 255) if ev.status == EVENT_STATUS_ACKNOWLEDGED else (160, 220, 160))
                cv2.putText(frame, ev_str, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, st_color, 1, cv2.LINE_AA)
                y += 16

    # Bottom Controls Legend
    controls_text = "KEYS: [C] Close Alert  [A] Ack  [E] Resolve  [R] Reset  [F] Fullscreen  [Q] Quit"
    cv2.putText(frame, controls_text, (12, panel_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)

    return frame

def main() -> int:
    parser = argparse.ArgumentParser(description="VisionFall Phase 5 movement tracker & event alerts")
    parser.add_argument("--camera", type=int, default=None, help="Override calibrated camera index")
    parser.add_argument("--config", default=None, help="Alternate camera configuration path")
    parser.add_argument("--video", default=None, help="Process a video file instead of webcam")
    parser.add_argument("--windowed", action="store_true", help="Start in a resizable window instead of full-screen")
    parser.add_argument("--mute", action="store_true", help="Start with audible alarm sound disabled")
    args = parser.parse_args()
    if not MODEL_PATH.is_file():
        print(f"ERROR: pose model missing: {MODEL_PATH}\nSee README for download instructions.")
        return 1
    cfg, _ = load_calibration(args.config)
    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        camera_index = args.camera if args.camera is not None else (cfg.camera_index if cfg else 0)
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else 0
        cap = cv2.VideoCapture(camera_index, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width if cfg else 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height if cfg else 480)
    if not cap.isOpened():
        print(f"ERROR: could not open {'video ' + args.video if args.video else 'camera'}.")
        return 1

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5)
    landmarker = None
    tracker = MovementTracker()
    posture_classifier = PostureClassifier()

    # Phase 5 Alert & Event Managers
    alert_mgr = AlertManager(enabled=not args.mute)
    event_mgr = FallEventManager(alert_manager=alert_mgr)

    start_clock = time.monotonic()
    screen_size = get_screen_size()
    fps_smooth, previous_clock, frame_idx, last_ms = 0.0, start_clock, 0, -1
    try:
        landmarker = vision.PoseLandmarker.create_from_options(options)
        window_name = "VisionFall - Phase 5 Event Management"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        fullscreen = not args.windowed
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        print("VisionFall Phase 5 running.")
        print("Controls: [C] Close Alert  [A] Acknowledge  [E] Resolve  [R] Reset  [F] Toggle Fullscreen  [Q] Quit")
        while True:
            # Detect if window was closed via the [X] button
            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    print("Window closed by user.")
                    break
            except Exception:
                pass

            ok, frame = cap.read()
            if not ok:
                print("Video ended." if args.video else "Camera frame unavailable.")
                break
            frame_interval_ms = 33.333
            if args.video:
                fps_meta = cap.get(cv2.CAP_PROP_FPS)
                if fps_meta and 0 < fps_meta < 120:
                    frame_interval_ms = 1000.0 / fps_meta
                pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                if pos_ms is not None and pos_ms > 0 and pos_ms > last_ms:
                    timestamp_ms = int(round(pos_ms))
                else:
                    timestamp_ms = int(round(frame_idx * frame_interval_ms))
                timestamp_ms = max(timestamp_ms, last_ms + 1)
            else:
                timestamp_ms = max(int((time.monotonic() - start_clock) * 1000), last_ms + 1)
            last_ms = timestamp_ms
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            raw = landmarker.detect_for_video(mp_image, timestamp_ms)
            landmarks = raw.pose_landmarks[0] if raw.pose_landmarks else None
            posture = posture_classifier.classify(landmarks)
            # UNKNOWN means the posture classifier lacks enough evidence; it
            # must not be treated as proof that the person is non-upright.
            # MovementTracker falls back to torso geometry in this case.
            posture_label = posture.label if posture.valid and posture.label != UNKNOWN else None
            movement = tracker.update(
                landmarks,
                timestamp_ms / 1000.0,
                posture_label=posture_label,
            )

            # Phase 5: Update fall event manager and trigger alarms if confirmed
            event_mgr.update(movement, posture)

            now = time.monotonic()
            instant = 1.0 / max(now - previous_clock, 1e-6)
            fps_smooth = instant if frame_idx == 0 else .9 * fps_smooth + .1 * instant
            previous_clock = now
            roi = clip_roi(cfg, frame.shape[1], frame.shape[0]) if cfg else None
            display_frame = draw_overlay(frame, raw, posture, movement, roi, fps_smooth, event_mgr)
            if fullscreen:
                display_frame = fit_frame_to_screen(display_frame, screen_size)
            cv2.imshow(window_name, display_frame)
            wait_ms = max(1, int(round(frame_interval_ms * 0.7))) if args.video else 1
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("c"), ord("C")):
                closed = event_mgr.close_alert()
                if closed:
                    print(f"[{time.strftime('%X')}] Fall event {closed.id} CLOSED & RESOLVED. Alarm silenced.")
                else:
                    event_mgr.reset()
                    print(f"[{time.strftime('%X')}] Alert CLOSED & RESET. Alarm silenced.")
            if key in (ord("a"), ord("A")):
                ack = event_mgr.acknowledge_current()
                if ack:
                    print(f"[{time.strftime('%X')}] Fall event {ack.id} ACKNOWLEDGED. Alarm muted.")
                else:
                    print("No active event to acknowledge.")
            if key in (ord("e"), ord("E")):
                res = event_mgr.resolve_current()
                if res:
                    print(f"[{time.strftime('%X')}] Fall event {res.id} RESOLVED. Alarm stopped.")
                else:
                    print("No active event to resolve.")
            if key in (ord("r"), ord("R")):
                tracker.reset()
                posture_classifier.smoother.reset()
                event_mgr.reset()
                print(f"[{time.strftime('%X')}] Movement, posture, and alert state RESET.")
            if key in (ord("f"), ord("F")):
                fullscreen = not fullscreen
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            frame_idx += 1
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"ERROR during pose processing: {exc}")
        return 1
    finally:
        alert_mgr.stop_alarm()
        cap.release()
        cv2.destroyAllWindows()
        if landmarker is not None:
            landmarker.close()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
