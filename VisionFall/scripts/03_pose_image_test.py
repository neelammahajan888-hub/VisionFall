"""
VisionFall - offline pose pipeline test (no camera needed).

Runs the Pose Landmarker on a still image so the whole MediaPipe model
path can be verified on machines without a webcam (or in CI).

Run from the visionfall folder (venv active):
    python scripts\\03_pose_image_test.py --image path\\to\\photo.jpg
"""
import argparse
import sys
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"

KEY_LANDMARKS = {
    0: "nose", 11: "l_shoulder", 12: "r_shoulder",
    23: "l_hip", 24: "r_hip",
    25: "l_knee", 26: "r_knee",
    27: "l_ankle", 28: "r_ankle",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None,
                    help="Path to a photo containing one person. "
                         "If omitted, a CC-licensed sample is downloaded.")
    args = ap.parse_args()

    if not MODEL_PATH.is_file():
        print(f"FAIL: model not found at {MODEL_PATH}")
        return 1

    if args.image:
        image_path = Path(args.image)
        if not image_path.is_file():
            print(f"FAIL: image not found: {image_path}")
            return 1
    else:
        image_path = PROJECT_ROOT / "data" / "samples" / "pose_sample.jpg"
        if not image_path.is_file():
            # Creative-Commons-licensed sample photo of a standing person.
            # On network-restricted machines the download may fail: then this
            # test SKIPS (exit 0) instead of failing the whole suite.
            image_path.parent.mkdir(parents=True, exist_ok=True)
            url = "https://sspark.genspark.ai/i/axaQ3tgeAS1MqDF1?width=2560"
            try:
                print(f"Downloading CC-licensed sample image -> {image_path}")
                urllib.request.urlretrieve(url, image_path)
            except Exception as exc:  # urllib.error.URLError / HTTPError, etc.
                print(f"SKIP: could not download sample image ({exc}).")
                print("Place any photo containing one full-body person at "
                      "data/samples/pose_sample.jpg (or pass --image <path>) "
                      "and re-run this script.")
                return 0

    bgr = cv2.imread(str(image_path))
    if bgr is None:
        print(f"FAIL: could not read image {image_path}")
        return 1

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)
    result = landmarker.detect(mp_image)
    landmarker.close()

    if not result.pose_landmarks:
        print("FAIL: no person detected in the test image")
        return 1

    lms = result.pose_landmarks[0]
    print("PASS: pose detected. Key landmark visibility:")
    for idx, name in KEY_LANDMARKS.items():
        print(f"  {name:11s} visibility={lms[idx].visibility:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
