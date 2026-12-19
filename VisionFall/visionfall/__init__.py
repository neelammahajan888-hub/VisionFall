"""VisionFall - reusable configuration, detection, and event management modules.

Package layout:
    visionfall.camera_config      - camera/ROI configuration persistence + validation
    visionfall.posture_classifier - heuristic rule-based posture classification
    visionfall.movement_tracker   - time-based movement and fall-candidate tracking
    visionfall.alert_manager      - audible alarm and alert status management
    visionfall.fall_event_manager - fall event lifecycle and SQLite persistence
"""

__version__ = "0.5.0"

from visionfall.camera_config import CameraConfig, ConfigError, find_config, load_config, save_config
from visionfall.posture_classifier import PostureClassifier, FrameClassification, STANDING, SITTING, BENDING, LYING, UNKNOWN
from visionfall.movement_tracker import MovementTracker, MovementConfig, MovementResult
from visionfall.alert_manager import AlertManager, ALARM_ACTIVE, ALARM_MUTED, ALARM_OFF
from visionfall.fall_event_manager import FallEvent, FallEventManager, EVENT_STATUS_NEW, EVENT_STATUS_ACKNOWLEDGED, EVENT_STATUS_RESOLVED

__all__ = [
    "CameraConfig", "ConfigError", "find_config", "load_config", "save_config",
    "PostureClassifier", "FrameClassification", "STANDING", "SITTING", "BENDING", "LYING", "UNKNOWN",
    "MovementTracker", "MovementConfig", "MovementResult",
    "AlertManager", "ALARM_ACTIVE", "ALARM_MUTED", "ALARM_OFF",
    "FallEvent", "FallEventManager", "EVENT_STATUS_NEW", "EVENT_STATUS_ACKNOWLEDGED", "EVENT_STATUS_RESOLVED",
]
