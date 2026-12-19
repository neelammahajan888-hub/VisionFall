"""Tests for visionfall.alert_manager (Phase 5)."""
from pathlib import Path
import pytest

from visionfall.alert_manager import (
    AlertManager,
    ALARM_ACTIVE,
    ALARM_MUTED,
    ALARM_OFF,
)


def test_alert_manager_initial_state(tmp_path: Path) -> None:
    sound_file = tmp_path / "alarm.wav"
    sound_file.write_bytes(b"RIFF" + b"\x00" * 40)

    mgr = AlertManager(sound_path=sound_file)
    assert mgr.status == ALARM_OFF
    assert not mgr.alarm_active
    assert not mgr.alarm_muted
    assert mgr.last_error is None


def test_alert_manager_start_mute_stop_lifecycle(tmp_path: Path) -> None:
    sound_file = tmp_path / "alarm.wav"
    sound_file.write_bytes(b"RIFF" + b"\x00" * 40)

    mgr = AlertManager(sound_path=sound_file)

    # Start alarm
    started = mgr.start_alarm()
    assert started is True
    assert mgr.alarm_active is True
    assert mgr.status == ALARM_ACTIVE

    # Idempotent start
    assert mgr.start_alarm() is True
    assert mgr.status == ALARM_ACTIVE

    # Mute alarm
    mgr.mute_alarm()
    assert mgr.alarm_active is False
    assert mgr.alarm_muted is True
    assert mgr.status == ALARM_MUTED

    # Stop alarm
    mgr.stop_alarm()
    assert mgr.alarm_active is False
    assert mgr.alarm_muted is False
    assert mgr.status == ALARM_OFF


def test_alert_manager_missing_sound_file(tmp_path: Path) -> None:
    missing_file = tmp_path / "non_existent_alarm.wav"
    mgr = AlertManager(sound_path=missing_file)

    # Should not raise exception
    started = mgr.start_alarm()
    assert started is False
    assert mgr.alarm_active is True  # State is active even if audio output failed
    assert mgr.last_error is not None
    assert "Alarm sound missing" in mgr.last_error

    mgr.stop_alarm()
    assert mgr.status == ALARM_OFF


def test_alert_manager_disabled(tmp_path: Path) -> None:
    sound_file = tmp_path / "alarm.wav"
    sound_file.write_bytes(b"RIFF" + b"\x00" * 40)

    mgr = AlertManager(sound_path=sound_file, enabled=False)
    assert mgr.start_alarm() is False
    assert mgr.status == ALARM_OFF


def test_alert_manager_reset(tmp_path: Path) -> None:
    sound_file = tmp_path / "alarm.wav"
    sound_file.write_bytes(b"RIFF" + b"\x00" * 40)

    mgr = AlertManager(sound_path=sound_file)
    mgr.start_alarm()
    mgr.last_error = "some previous error"

    mgr.reset()
    assert mgr.status == ALARM_OFF
    assert mgr.last_error is None
