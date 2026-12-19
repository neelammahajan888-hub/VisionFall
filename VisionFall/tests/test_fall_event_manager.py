"""Tests for visionfall.fall_event_manager (Phase 5)."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import pytest

from visionfall.alert_manager import AlertManager, ALARM_ACTIVE, ALARM_MUTED, ALARM_OFF
from visionfall.fall_event_manager import (
    FallEventManager,
    FallEvent,
    EVENT_STATUS_NEW,
    EVENT_STATUS_ACKNOWLEDGED,
    EVENT_STATUS_RESOLVED,
)


@dataclass
class DummyMovement:
    fall_confirmed: bool = False
    confidence: float = 0.95
    hip_y: Optional[float] = 0.72
    torso_y: Optional[float] = 0.68
    hip_drop: Optional[float] = 0.28
    torso_drop: Optional[float] = 0.31
    torso_angle_deg: Optional[float] = 68.5


@dataclass
class DummyPosture:
    label: str = "LYING"
    valid: bool = True
    confidence: float = 0.98


def test_fall_event_manager_init_empty_db(tmp_path: Path) -> None:
    db_file = tmp_path / "test_events.db"
    mgr = FallEventManager(db_path=db_file)

    assert mgr.active_event is None
    assert mgr._last_event_counter == 0
    assert mgr.get_recent_events() == []


def test_normal_movement_does_not_create_event(tmp_path: Path) -> None:
    db_file = tmp_path / "test_events.db"
    mgr = FallEventManager(db_path=db_file)

    movement = DummyMovement(fall_confirmed=False)
    result = mgr.update(movement, DummyPosture(label="STANDING"))

    assert result is None
    assert mgr.active_event is None
    assert mgr.get_recent_events() == []
    assert mgr.alert_manager.status == ALARM_OFF


def test_confirmed_fall_creates_exactly_one_event_and_triggers_alarm(tmp_path: Path) -> None:
    db_file = tmp_path / "test_events.db"
    sound_file = tmp_path / "alarm.wav"
    sound_file.write_bytes(b"RIFF" + b"\x00" * 40)

    alert_mgr = AlertManager(sound_path=sound_file)
    event_mgr = FallEventManager(db_path=db_file, alert_manager=alert_mgr)

    movement = DummyMovement(fall_confirmed=True, confidence=0.92, hip_drop=0.25, torso_angle_deg=72.0)
    posture = DummyPosture(label="LYING")

    event = event_mgr.update(movement, posture)
    assert event is not None
    assert event.id == "FALL-0001"
    assert event.event_type == "FALL-LIKE EVENT"
    assert event.posture == "LYING"
    assert event.confidence == pytest.approx(0.92)
    assert event.status == EVENT_STATUS_NEW
    assert event.hip_drop == pytest.approx(0.25)
    assert event.torso_angle == pytest.approx(72.0)
    assert event_mgr.active_event == event
    assert alert_mgr.status == ALARM_ACTIVE

    # Check persistence
    recent = event_mgr.get_recent_events()
    assert len(recent) == 1
    assert recent[0].id == "FALL-0001"
    assert recent[0].status == EVENT_STATUS_NEW


def test_duplicate_prevention_sustained_fall(tmp_path: Path) -> None:
    """If a person remains on the floor for 50 frames, do NOT create 50 events."""
    db_file = tmp_path / "test_events.db"
    sound_file = tmp_path / "alarm.wav"
    sound_file.write_bytes(b"RIFF" + b"\x00" * 40)

    alert_mgr = AlertManager(sound_path=sound_file)
    event_mgr = FallEventManager(db_path=db_file, alert_manager=alert_mgr)

    movement = DummyMovement(fall_confirmed=True)
    posture = DummyPosture(label="LYING")

    # Simulate 50 frames of person staying fallen
    events = [event_mgr.update(movement, posture) for _ in range(50)]

    # All returned events should be identical
    assert all(e.id == "FALL-0001" for e in events)
    # Database must contain exactly 1 row
    assert len(event_mgr.get_recent_events()) == 1


def test_event_lifecycle_acknowledge_and_resolve(tmp_path: Path) -> None:
    db_file = tmp_path / "test_events.db"
    sound_file = tmp_path / "alarm.wav"
    sound_file.write_bytes(b"RIFF" + b"\x00" * 40)

    alert_mgr = AlertManager(sound_path=sound_file)
    event_mgr = FallEventManager(db_path=db_file, alert_manager=alert_mgr)

    event_mgr.update(DummyMovement(fall_confirmed=True), DummyPosture(label="SITTING"))
    assert alert_mgr.status == ALARM_ACTIVE

    # 1. Acknowledge
    ack_event = event_mgr.acknowledge_current()
    assert ack_event is not None
    assert ack_event.status == EVENT_STATUS_ACKNOWLEDGED
    assert ack_event.acknowledged_at is not None
    assert alert_mgr.status == ALARM_MUTED

    # Verify DB updated
    db_events = event_mgr.get_recent_events()
    assert db_events[0].status == EVENT_STATUS_ACKNOWLEDGED
    assert db_events[0].acknowledged_at is not None

    # Person still fallen on next frames -> status stays ACKNOWLEDGED, no duplicates
    for _ in range(10):
        ev = event_mgr.update(DummyMovement(fall_confirmed=True), DummyPosture(label="SITTING"))
        assert ev.status == EVENT_STATUS_ACKNOWLEDGED
        assert alert_mgr.status == ALARM_MUTED

    assert len(event_mgr.get_recent_events()) == 1

    # 2. Resolve
    res_event = event_mgr.resolve_current()
    assert res_event is not None
    assert res_event.status == EVENT_STATUS_RESOLVED
    assert res_event.resolved_at is not None
    assert alert_mgr.status == ALARM_OFF

    # Verify DB updated
    db_events = event_mgr.get_recent_events()
    assert db_events[0].status == EVENT_STATUS_RESOLVED
    assert db_events[0].resolved_at is not None


def test_recovery_and_subsequent_fall(tmp_path: Path) -> None:
    """After resolution and recovery, a subsequent fall creates FALL-0002."""
    db_file = tmp_path / "test_events.db"
    sound_file = tmp_path / "alarm.wav"
    sound_file.write_bytes(b"RIFF" + b"\x00" * 40)

    alert_mgr = AlertManager(sound_path=sound_file)
    event_mgr = FallEventManager(db_path=db_file, alert_manager=alert_mgr)

    # First fall
    event_mgr.update(DummyMovement(fall_confirmed=True), DummyPosture(label="LYING"))
    event_mgr.resolve_current()

    # Recovery: person stands back up (fall_confirmed becomes False)
    event_mgr.update(DummyMovement(fall_confirmed=False), DummyPosture(label="STANDING"))
    assert event_mgr.active_event is None

    # Subsequent fall occurs
    ev2 = event_mgr.update(DummyMovement(fall_confirmed=True), DummyPosture(label="LYING"))
    assert ev2 is not None
    assert ev2.id == "FALL-0002"
    assert ev2.status == EVENT_STATUS_NEW
    assert alert_mgr.status == ALARM_ACTIVE

    recent = event_mgr.get_recent_events()
    assert len(recent) == 2
    assert recent[0].id == "FALL-0002"
    assert recent[1].id == "FALL-0001"


def test_close_alert_lifecycle(tmp_path: Path) -> None:
    db_file = tmp_path / "test_events.db"
    sound_file = tmp_path / "alarm.wav"
    sound_file.write_bytes(b"RIFF" + b"\x00" * 40)

    alert_mgr = AlertManager(sound_path=sound_file)
    event_mgr = FallEventManager(db_path=db_file, alert_manager=alert_mgr)

    event_mgr.update(DummyMovement(fall_confirmed=True), DummyPosture(label="LYING"))
    assert alert_mgr.status == ALARM_ACTIVE

    # Close alert directly
    closed = event_mgr.close_alert()
    assert closed is not None
    assert closed.status == EVENT_STATUS_RESOLVED
    assert alert_mgr.status == ALARM_OFF
    assert event_mgr.active_event is None

    # Database retains resolved record
    events = event_mgr.get_recent_events()
    assert len(events) == 1
    assert events[0].status == EVENT_STATUS_RESOLVED


def test_reset_lifecycle(tmp_path: Path) -> None:
    db_file = tmp_path / "test_events.db"
    sound_file = tmp_path / "alarm.wav"
    sound_file.write_bytes(b"RIFF" + b"\x00" * 40)

    alert_mgr = AlertManager(sound_path=sound_file)
    event_mgr = FallEventManager(db_path=db_file, alert_manager=alert_mgr)

    event_mgr.update(DummyMovement(fall_confirmed=True), DummyPosture(label="LYING"))
    assert alert_mgr.status == ALARM_ACTIVE

    # Explicit reset
    event_mgr.reset()
    assert event_mgr.active_event is None
    assert alert_mgr.status == ALARM_OFF

    # Historical event is still preserved in DB!
    assert len(event_mgr.get_recent_events()) == 1


def test_sqlite_persistence_across_restarts(tmp_path: Path) -> None:
    db_file = tmp_path / "persistent_events.db"
    sound_file = tmp_path / "alarm.wav"
    sound_file.write_bytes(b"RIFF" + b"\x00" * 40)

    # Session 1
    mgr1 = FallEventManager(db_path=db_file, alert_manager=AlertManager(sound_path=sound_file))
    mgr1.update(DummyMovement(fall_confirmed=True), DummyPosture(label="LYING"))
    mgr1.resolve_current()

    # Session 2: Fresh instance pointing to the same database
    mgr2 = FallEventManager(db_path=db_file, alert_manager=AlertManager(sound_path=sound_file))
    assert mgr2._last_event_counter == 1
    assert len(mgr2.get_recent_events()) == 1
    assert mgr2.get_recent_events()[0].id == "FALL-0001"

    # New fall in Session 2 starts from FALL-0002
    ev2 = mgr2.update(DummyMovement(fall_confirmed=True), DummyPosture(label="LYING"))
    assert ev2.id == "FALL-0002"


def test_missing_alarm_file_graceful_tolerance(tmp_path: Path) -> None:
    db_file = tmp_path / "test_events.db"
    missing_sound = tmp_path / "nonexistent.wav"

    alert_mgr = AlertManager(sound_path=missing_sound)
    event_mgr = FallEventManager(db_path=db_file, alert_manager=alert_mgr)

    # Should not crash, and still record the event
    event = event_mgr.update(DummyMovement(fall_confirmed=True), DummyPosture(label="LYING"))
    assert event is not None
    assert event.id == "FALL-0001"
    assert len(event_mgr.get_recent_events()) == 1
    assert alert_mgr.last_error is not None
