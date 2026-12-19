"""VisionFall Phase 5: Audible alarm and visual alert management."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

__all__ = ["AlertManager", "ALARM_ACTIVE", "ALARM_MUTED", "ALARM_OFF"]

ALARM_ACTIVE = "ACTIVE"
ALARM_MUTED = "MUTED"
ALARM_OFF = "OFF"


class AlertManager:
    """Manages audible alarm playback and alert status."""

    def __init__(
        self,
        sound_path: Optional[Path | str] = None,
        enabled: bool = True,
    ) -> None:
        if sound_path is None:
            sound_path = Path(__file__).resolve().parent.parent / "data" / "alarm.wav"
        self.sound_path: Path = Path(sound_path)
        self.enabled: bool = enabled
        self.alarm_active: bool = False
        self.alarm_muted: bool = False
        self.last_error: Optional[str] = None
        self._winsound = None

        if sys.platform == "win32":
            try:
                import winsound
                self._winsound = winsound
            except ImportError:
                self._winsound = None

    @property
    def status(self) -> str:
        if self.alarm_active:
            return ALARM_ACTIVE
        if self.alarm_muted:
            return ALARM_MUTED
        return ALARM_OFF

    def start_alarm(self) -> bool:
        """Start the audible alarm loop asynchronously if not already active."""
        if not self.enabled:
            return False
        if self.alarm_active:
            return True  # Already sounding, do NOT restart audio instance

        self.alarm_active = True
        self.alarm_muted = False
        self.last_error = None

        if not self.sound_path.is_file():
            self.last_error = f"Alarm sound missing: {self.sound_path.name}"
            return False

        if self._winsound is not None:
            try:
                flags = (
                    self._winsound.SND_FILENAME
                    | self._winsound.SND_ASYNC
                    | self._winsound.SND_LOOP
                )
                self._winsound.PlaySound(str(self.sound_path), flags)
                return True
            except Exception as exc:
                self.last_error = f"Audio playback error: {exc}"
                return False
        return True

    def stop_alarm(self) -> None:
        """Stop playback and deactivate alarm."""
        self.alarm_active = False
        self.alarm_muted = False
        if self._winsound is not None:
            try:
                self._winsound.PlaySound(None, self._winsound.SND_PURGE)
            except Exception:
                pass

    def mute_alarm(self) -> None:
        """Stop audible sound while marking alarm as acknowledged/muted."""
        self.alarm_active = False
        self.alarm_muted = True
        if self._winsound is not None:
            try:
                self._winsound.PlaySound(None, self._winsound.SND_PURGE)
            except Exception:
                pass

    def reset(self) -> None:
        """Reset alarm state to OFF."""
        self.stop_alarm()
        self.last_error = None
