"""VisionFall - Phase 2: camera calibration and monitored-ROI selection.

Run from the project root (venv active):
    python scripts\\04_calibration_roi.py            # camera 0
    python scripts\\04_calibration_roi.py --camera 1 # other camera

What it does
------------
1. Opens the webcam (DirectShow on Windows) and shows a live preview.
2. On C: freezes a calibration frame and asks you to drag the monitored
   rectangle (ROI) over the area where the elderly person will be.
3. Validates the selection (positive size, inside frame, not tiny).
4. On S: saves config/camera_config.json atomically.
   On R: redo the selection. On Q / ESC: exit without saving anything.

Keys: C = capture frame  |  ENTER/SPACE = accept ROI  |  R = redo ROI
      S = save configuration  |  Q / ESC = quit (nothing is written)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2

# Make the reusable visionfall package importable when run as a script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visionfall.camera_config import (  # noqa: E402
    MIN_ROI_SIDE_PX,
    CameraConfig,
    ConfigError,
    build_config,
    find_config,
    load_config,
    save_config,
    validate_roi,
)

WINDOW_NAME = "VisionFall - Camera Calibration"   # ASCII only: cv2.putText
                                                 # cannot render em dashes

# --------------------------------------------------------------------------
# Mouse-based ROI fallback (used only if cv2.selectROI is unavailable)
# --------------------------------------------------------------------------
class _MouseRectSelector:
    """Minimal drag-a-rectangle collector used as a selectROI fallback."""

    def __init__(self) -> None:
        self.start: Optional[Tuple[int, int]] = None
        self.end: Optional[Tuple[int, int]] = None
        self.drawing = False

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start, self.end, self.drawing = (x, y), (x, y), True
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.end, self.drawing = (x, y), False


def _select_roi_fallback(frame, window: str) -> Optional[Tuple[int, int, int, int]]:
    """cv2.selectROI replacement for builds where it is unavailable."""
    selector = _MouseRectSelector()
    cv2.setMouseCallback(window, selector.on_mouse)

    while True:
        preview = frame.copy()
        if selector.start and selector.end:
            x1, y1 = selector.start
            x2, y2 = selector.end
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
        _put_help(preview, "Drag the monitored area, then press ENTER (R = redo)")
        cv2.imshow(window, preview)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32) and selector.start and selector.end:   # ENTER/SPACE
            x1, x2 = sorted((selector.start[0], selector.end[0]))
            y1, y2 = sorted((selector.start[1], selector.end[1]))
            return (x1, y1, x2 - x1, y2 - y1)
        if key in (ord("r"), ord("R")):
            selector.start = selector.end = None
            selector.drawing = False
        if key in (27, ord("q")):
            return None


def _select_roi(frame, window: str) -> Optional[Tuple[int, int, int, int]]:
    """Prefer cv2.selectROI (OpenCV >= 3.2); guard with hasattr."""
    if hasattr(cv2, "selectROI"):
        roi = cv2.selectROI(window, frame, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(window)
        if roi == (0, 0, 0, 0):
            return None
        return tuple(int(v) for v in roi)   # type: ignore[return-value]
    return _select_roi_fallback(frame, window)


# --------------------------------------------------------------------------
# Overlay helpers
# --------------------------------------------------------------------------
def _put_help(frame, lines: List[str]) -> None:
    y = 24
    for line in lines:
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (255, 255, 255), 1, cv2.LINE_AA)
        y += 22


def _draw_saved_roi(frame, cfg: Optional[CameraConfig]) -> None:
    """Show the currently saved ROI as a yellow rectangle, if it exists."""
    if cfg is None:
        return
    x, y, w, h = cfg.roi_x, cfg.roi_y, cfg.roi_width, cfg.roi_height
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
    cv2.putText(frame, "saved ROI", (x, max(y - 6, 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------
# Calibration workflow
# --------------------------------------------------------------------------
def capture_calibrated_roi(
    cap,
    window: str,
    camera_index: int,
    backend_name: str,
    existing: Optional[CameraConfig],
) -> Optional[CameraConfig]:
    """Interactive loop: freeze a frame, select + validate an ROI.

    Returns a validated CameraConfig, or None if the user aborted.
    """
    while True:
        # Grab a fresh calibration frame from the live feed.
        ok, frame = cap.read()
        if not ok or frame is None:
            print("ERROR: could not grab a frame from the camera.")
            return None

        h, w = frame.shape[:2]
        _draw_saved_roi(frame, existing)
        _put_help(frame, [
            f"Live preview  ({w}x{h})  Camera {camera_index} [{backend_name}]",
            "C = capture frame and select monitored area",
            "Q or ESC = quit (nothing is saved)",
        ])
        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (27, ord("q")):          # ESC or Q
            return None
        if key in (ord("c"), ord("C")):
            frozen = frame.copy()
            _put_help(frozen, ["C = capture frame and select monitored area"])
            cv2.imshow(window, frozen)
            roi = _select_roi(frozen, window)
            if roi is None:
                print("ROI selection cancelled - still in live preview.")
                continue

            try:
                validate_roi(roi, w, h)
            except ConfigError as exc:
                # Do not save anything; let the user try again.
                print(f"INVALID ROI ({roi[0]}, {roi[1]}, {roi[2]}x{roi[3]}): {exc}")
                print(f"Draw a rectangle of at least "
                      f"{MIN_ROI_SIDE_PX}x{MIN_ROI_SIDE_PX} inside the frame.")
                continue

            # Confirmation screen: accept (ENTER/SPACE) or redo (R).
            x, y, rw, rh = roi
            confirm = frozen.copy()
            cv2.rectangle(confirm, (x, y), (x + rw, y + rh), (0, 255, 0), 2)
            _put_help(confirm, [
                f"ROI OK: ({x}, {y}) {rw}x{rh}",
                "ENTER/SPACE = confirm   R = redo",
            ])
            cv2.imshow(window, confirm)

            while True:
                k = cv2.waitKey(0) & 0xFF
                if k in (13, 32):          # ENTER or SPACE -> confirmed
                    return build_config(
                        camera_index=camera_index,
                        camera_backend=backend_name,
                        frame_width=w,
                        frame_height=h,
                        roi=roi,
                    )
                if k in (ord("r"), ord("R")):
                    break                   # back to live preview
                if k in (27, ord("q")):
                    return None


def open_camera(camera_index: int, prefer_dshow: bool):
    """Open a webcam; returns (cap, backend_name) or raises RuntimeError."""
    # DirectShow is the reliable backend on Windows; MSMF can hang on open.
    backend = cv2.CAP_DSHOW if prefer_dshow and sys.platform == "win32" else 0
    backend_name = "dshow" if backend == cv2.CAP_DSHOW else "auto"
    cap = cv2.VideoCapture(camera_index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Could not open camera {camera_index} (backend: {backend_name}).\n"
            "Close any app using the webcam (Teams/Zoom/browser), then retry.\n"
            "Run scripts\\01_camera_probe.py to list usable camera indices.")
    return cap, backend_name


def main() -> int:
    ap = argparse.ArgumentParser(description="VisionFall camera calibration (Phase 2)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--config", default=None,
                    help="Alternate config path (default: config/camera_config.json)")
    args = ap.parse_args()
    config_path = find_config(args.config)

    existing: Optional[CameraConfig] = None
    if config_path.is_file():
        try:
            existing = load_config(config_path)
            print(f"Existing configuration loaded from {config_path}")
            print(f"  ROI ({existing.roi_x}, {existing.roi_y}) "
                  f"{existing.roi_width}x{existing.roi_height}, "
                  f"calibrated {existing.calibrated_at}")
        except ConfigError as exc:
            # Malformed config must not crash the tool: start fresh.
            print(f"WARNING: existing config is invalid and will be ignored:\n  {exc}")
    else:
        print(f"No existing configuration at {config_path} - starting fresh.")

    try:
        cap, backend_name = open_camera(args.camera, prefer_dshow=True)
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 1

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        print("Camera opened. Select the monitored area, then save (S) or quit (Q).")
        cfg = capture_calibrated_roi(
            cap, WINDOW_NAME, args.camera, backend_name, existing)
        if cfg is None:
            print("Calibration closed WITHOUT changing the saved configuration.")
            return 0

        save_config(cfg, config_path)
        print(f"Configuration saved to {config_path}:")
        print(cfg.to_dict())
        return 0
    except ConfigError as exc:
        print(f"ERROR: {exc}")
        return 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
        time.sleep(0.2)   # DirectShow needs a moment to release the device


if __name__ == "__main__":
    sys.exit(main())
