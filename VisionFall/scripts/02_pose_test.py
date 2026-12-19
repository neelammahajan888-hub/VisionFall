"""
VisionFall - Phase 1 verification: camera + MediaPipe Pose Landmarker on CPU.

Run from the visionfall folder (venv active):
    python scripts\\02_pose_test.py --camera 0

Keys: q = quit
"""
import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Project root (visionfall/) so the model path works from any working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Landmarks VisionFall actually depends on (index -> label)
KEY_LANDMARKS = {
    0: "nose", 11: "l_shoulder", 12: "r_shoulder",
    23: "l_hip", 24: "r_hip",
    25: "l_knee", 26: "r_knee",
    27: "l_ankle", 28: "r_ankle",
}
# Skeleton edges for drawing (all within the 33 MediaPipe landmarks)
EDGES = [(11, 12), (11, 23), (12, 24), (23, 24),
         (11, 13), (13, 15), (12, 14), (14, 16),
         (23, 25), (25, 27), (24, 26), (26, 28),
         (0, 11), (0, 12)]


def build_landmarker(model_path: str) -> vision.PoseLandmarker:
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,   # timestamped frames, sync API
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", default=str(PROJECT_ROOT / "models" / "pose_landmarker_lite.task"))
    args = ap.parse_args()

    if not Path(args.model).is_file():
        raise SystemExit(
            f"Model file not found: {args.model}\n"
            "Download it with:\n"
            '  Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/'
            'pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task" '
            '-OutFile "models\\pose_landmarker_lite.task"'
        )

    landmarker = build_landmarker(args.model)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # small frames = CPU headroom
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}. "
                         "Run scripts/01_camera_probe.py first.")

    print("Camera opened. Press 'q' in the video window to quit.")
    fps_smoothed, t_prev = 0.0, time.perf_counter()
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame grab failed - stopping.")
            break

        # MediaPipe wants RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO mode needs strictly increasing timestamps
        timestamp_ms = frame_idx * 33  # ~30 fps nominal

        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.pose_landmarks:
            lms = result.pose_landmarks[0]
            h, w = frame.shape[:2]

            # draw skeleton lines
            for a, b in EDGES:
                pa, pb = lms[a], lms[b]
                if pa.visibility > 0.5 and pb.visibility > 0.5:
                    cv2.line(frame,
                             (int(pa.x * w), int(pa.y * h)),
                             (int(pb.x * w), int(pb.y * h)),
                             (0, 255, 0), 2)
            # draw all 33 landmarks; key ones highlighted
            for i, lm in enumerate(lms):
                x, y = int(lm.x * w), int(lm.y * h)
                color = (0, 255, 255) if i in KEY_LANDMARKS else (255, 255, 255)
                cv2.circle(frame, (x, y), 4 if i in KEY_LANDMARKS else 2,
                           color, -1)

            # on-screen visibility of the landmarks VisionFall depends on
            y0 = 24
            for idx, name in KEY_LANDMARKS.items():
                v = lms[idx].visibility
                cv2.putText(frame, f"{name} {v:.2f}", (10, y0),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (0, 255, 0) if v > 0.6 else (0, 0, 255), 1)
                y0 += 20

            # console report every 30 frames (avoid console spam)
            if frame_idx % 30 == 0:
                report = "  ".join(
                    f"{name}:{lms[idx].visibility:.2f}"
                    for idx, name in KEY_LANDMARKS.items())
                print(f"[frame {frame_idx:5d}] visibility -> {report}")
        else:
            cv2.putText(frame, "NO PERSON DETECTED", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # FPS overlay (exponential moving average)
        now = time.perf_counter()
        inst_fps = 1.0 / max(now - t_prev, 1e-6)
        fps_smoothed = inst_fps if frame_idx == 0 else \
            0.9 * fps_smoothed + 0.1 * inst_fps
        t_prev = now
        cv2.putText(frame, f"FPS: {fps_smoothed:.1f}",
                    (frame.shape[1] - 130, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("VisionFall Phase 1 - pose test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
