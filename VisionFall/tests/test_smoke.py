"""VisionFall - Phase 1 smoke tests (no camera required).

Run:  pytest tests/ -v   (from the visionfall folder, venv active)
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_dependencies_import():
    import cv2  # noqa: F401
    import mediapipe  # noqa: F401
    import numpy  # noqa: F401


def test_tasks_api_available():
    """The legacy mp.solutions API is gone in mediapipe 1.x - the Tasks API
    (PoseLandmarker) is the supported path VisionFall is built on."""
    from mediapipe.tasks.python import vision

    assert hasattr(vision, "PoseLandmarker")
    assert hasattr(vision.PoseLandmarkerOptions, "__init__")


def test_model_file_present():
    model = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"
    assert model.is_file(), (
        "models/pose_landmarker_lite.task missing - see README for the "
        "Invoke-WebRequest download command"
    )
    # lite model is ~5.5 MB; anything under 1 MB is a bad/incomplete download
    assert model.stat().st_size > 1_000_000


def test_scripts_compile():
    import py_compile

    for script in PROJECT_ROOT.glob("scripts/*.py"):
        py_compile.compile(str(script), doraise=True)
