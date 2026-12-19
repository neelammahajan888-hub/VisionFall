"""
VisionFall - Phase 3 demo: real-time posture classification overlay.

Run from the project root (venv active):
    python scripts\\05_posture_test.py                 # use saved calibration
    python scripts\\05_posture_test.py --camera 1     # override camera index
    python scripts\\05_posture_test.py --video clip.mp4  # test on a recorded file

Uses config/camera_config.json (Phase 2) for camera index, backend and the
monitored ROI. Falls back to camera 0 / full frame if no config exists.

Keys: Q or ESC = quit | F = toggle full-screen | R = toggle full-frame ROI
      S = reset temporal smoothing
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visionfall.camera_config import (  # noqa: E402
    CameraConfig,
    ConfigError,
    find_config,
    load_config,
)
from visionfall.posture_classifier import (  # noqa: E402
    BENDING, LYING, SITTING, STANDING, UNKNOWN,
    PostureClassifier,
)

MODEL_PATH = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"

EDGES = [(11, 12), (11, 23), (12, 24), (23, 24),
         (11, 13), (13, 15), (12, 14), (14, 16),
         (23, 25), (25, 27), (24, 26), (26, 28),
         (0, 11), (0, 12)]

# Label -> (BGR color, is-alert-ish) - posture only, NO fall logic here
LABEL_STYLE = {
    STANDING: ((0, 200, 0), False),
    SITTING: ((255, 170, 0), False),
    BENDING: ((0, 170, 255), False),
    LYING: ((0, 0, 230), True),
    UNKNOWN: ((160, 160, 160), False),
}


def load_calibration(config_arg: Optional[str]) -> Tuple[Optional[CameraConfig], Path]:
    """Load Phase 2 calibration; a missing/invalid config is not fatal."""
    path = find_config(config_arg)
    if not path.is_file():
        print(f"No calibration at {path} - using camera 0, full frame.")
        return None, path
    try:
        cfg = load_config(path)
        print(f"Calibration loaded: camera {cfg.camera_index} "
              f"[{cfg.camera_backend}], ROI ({cfg.roi_x}, {cfg.roi_y}) "
              f"{cfg.roi_width}x{cfg.roi_height}")
        return cfg, path
    except ConfigError as exc:
        print(f"WARNING: calibration invalid, ignoring ({exc})")
        return None, path


def clip_roi_to_frame(cfg: CameraConfig, w: int, h: int) -> Tuple[int, int, int, int]:
    """The saved ROI may exceed the actual frame (camera delivered another
    size); clip it so drawing never goes out of bounds."""
    x2 = min(cfg.roi_x + cfg.roi_width, w)
    y2 = min(cfg.roi_y + cfg.roi_height, h)
    return max(cfg.roi_x, 0), max(cfg.roi_y, 0), max(x2, 0), max(y2, 0)


def get_screen_size() -> Optional[Tuple[int, int]]:
    """Return the Windows desktop size when available (no extra dependency)."""
    if sys.platform == "win32":
        try:
            import ctypes
            user32 = ctypes.windll.user32
            return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
        except (AttributeError, OSError):
            return None
    return None


def fit_frame_to_screen(frame, screen_size: Optional[Tuple[int, int]]):
    """Scale a preview frame to fit the screen without distorting its aspect ratio."""
    if not screen_size:
        return frame
    screen_w, screen_h = screen_size
    frame_h, frame_w = frame.shape[:2]
    if screen_w <= 0 or screen_h <= 0 or frame_w <= 0 or frame_h <= 0:
        return frame
    scale = min(screen_w / frame_w, screen_h / frame_h)
    out_w = max(1, int(frame_w * scale))
    out_h = max(1, int(frame_h * scale))
    resized = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((screen_h, screen_w, 3), dtype=frame.dtype)
    x = (screen_w - out_w) // 2
    y = (screen_h - out_h) // 2
    canvas[y:y + out_h, x:x + out_w] = resized
    return canvas


def draw_overlay(frame, result_mp, result, fps: float,
                 roi_box: Optional[Tuple[int, int, int, int]], in_roi: bool) -> None:
    """Skeleton + label + confidence + FPS + ROI box (posture only).

    result_mp  - the raw MediaPipe PoseLandmarkerResult (may be empty)
    result     - the FrameClassification from visionfall.posture_classifier
    """
    color, _ = LABEL_STYLE.get(result.label, ((160, 160, 160), False))

    if result_mp is not None and result_mp.pose_landmarks:
        lms = result_mp.pose_landmarks[0]
        h, w = frame.shape[:2]
        for a, b in EDGES:
            pa, pb = lms[a], lms[b]
            if pa.visibility > 0.5 and pb.visibility > 0.5:
                cv2.line(frame, (int(pa.x * w), int(pa.y * h)),
                         (int(pb.x * w), int(pb.y * h)), (0, 255, 0), 2)
        for i, lm in enumerate(lms):
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)),
                       4 if i in (0, 11, 12, 23, 24, 25, 26, 27, 28)
                       else 2, (0, 255, 255) if i in (0, 11, 12, 23, 24, 25,
                                                       26, 27, 28) else (255, 255, 255),
                       -1)

    if roi_box:
        x1, y1, x2, y2 = roi_box
        cv2.rectangle(frame, (x1, y1), (x2, y2),
                      (0, 255, 255) if in_roi else (0, 160, 160), 2)

    # HUD: label big, confidence + raw label + FPS small
    cv2.putText(frame, f"POSTURE: {result.label}", (10, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"confidence: {result.confidence:.2f}   "
                       f"raw: {result.raw_label}", (10, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 84),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, f"reason: {result.reason[:70]}", (10, 106),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)


def main() -> int:
    ap = argparse.ArgumentParser(description="VisionFall posture demo (Phase 3)")
    ap.add_argument("--camera", type=int, default=None,
                    help="Override the calibrated camera index")
    ap.add_argument("--config", default=None, help="Alternate config path")
    ap.add_argument("--video", default=None,
                    help="Test on a recorded video file instead of the webcam")
    ap.add_argument("--windowed", action="store_true",
                    help="Start in a resizable window instead of full-screen")
    ap.add_argument("--full-frame-roi", action="store_true",
                    help="Use the entire captured frame as the monitored ROI")
    ap.add_argument("--width", type=int, default=None,
                    help="Request camera capture width (default: saved calibration or 640)")
    ap.add_argument("--height", type=int, default=None,
                    help="Request camera capture height (default: saved calibration or 480)")
    args = ap.parse_args()

    if not MODEL_PATH.is_file():
        print(f"ERROR: pose model missing at {MODEL_PATH} - see README.")
        return 1

    cfg, cfg_path = load_calibration(args.config)

    if args.video:
        cap = cv2.VideoCapture(args.video)
        backend_name = "video-file"
    else:
        camera_index = args.camera if args.camera is not None else \
            (cfg.camera_index if cfg else 0)
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else 0
        backend_name = "dshow" if backend == cv2.CAP_DSHOW else "auto"
        cap = cv2.VideoCapture(camera_index, backend)
        requested_width = args.width or (cfg.frame_width if cfg else 640)
        requested_height = args.height or (cfg.frame_height if cfg else 480)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, requested_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, requested_height)
    if not cap.isOpened():
        print(f"ERROR: could not open "
              f"{'video ' + args.video if args.video else 'camera'}.")
        return 1

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)
    classifier = PostureClassifier()

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera capture resolution: {actual_width}x{actual_height} "
          f"(requested {requested_width}x{requested_height})" if not args.video
          else f"Video frame size: {actual_width}x{actual_height}")
    print("Posture demo running (posture ONLY - no fall detection here).")
    print("Keys: Q/ESC quit | F toggle full-screen | R toggle full-frame ROI | S reset smoothing")
    fps_smoothed, t_prev, frame_idx = 0.0, time.perf_counter(), 0
    exit_code = 0
    fullscreen = not args.windowed
    full_frame_roi = bool(args.full_frame_roi)
    window_name = "VisionFall - Posture Classification"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    screen_size = get_screen_size()
    if fullscreen:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Stream ended." if args.video else "Frame grab failed.")
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result_mp = landmarker.detect_for_video(mp_image, frame_idx * 33)

            landmarks = result_mp.pose_landmarks[0] if result_mp.pose_landmarks else None
            result = classifier.classify(landmarks)

            h, w = frame.shape[:2]
            roi_box = ((0, 0, w, h) if full_frame_roi else
                       (clip_roi_to_frame(cfg, w, h) if cfg else None))
            in_roi = False
            if roi_box and landmarks:
                hip = landmarks[24]      # right hip as a cheap "inside ROI" test
                x1, y1, x2, y2 = roi_box
                in_roi = (x1 <= hip.x * w <= x2) and (y1 <= hip.y * h <= y2)

            now = time.perf_counter()
            inst = 1.0 / max(now - t_prev, 1e-6)
            fps_smoothed = inst if frame_idx == 0 else 0.9 * fps_smoothed + 0.1 * inst
            t_prev = now

            draw_overlay(frame, result_mp, result, fps_smoothed, roi_box, in_roi)
            display_frame = fit_frame_to_screen(frame, screen_size) if fullscreen else frame
            cv2.imshow(window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key in (ord("s"), ord("S")):
                classifier.smoother.reset()
                print("Smoothing state reset.")
            if key in (ord("f"), ord("F")):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    window_name, cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            if key in (ord("r"), ord("R")):
                full_frame_roi = not full_frame_roi
                print("ROI mode: " + ("FULL FRAME" if full_frame_roi
                                       else "SAVED CALIBRATION"))
            frame_idx += 1
    except KeyboardInterrupt:
        pass
    except ConfigError as exc:                  # never expected here, but be explicit
        print(f"ERROR: {exc}")
        exit_code = 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
