"""VisionFall Phase 5: Fall Event Management and Persistence.

Receives confirmed fall events from Phase 4 movement tracking,
creates uniquely identified events (e.g. FALL-0001), persists them
in SQLite, prevents duplicate events for sustained falls, and manages
the event lifecycle (NEW -> ACKNOWLEDGED -> RESOLVED).
"""
from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional

from visionfall.alert_manager import AlertManager, ALARM_ACTIVE, ALARM_MUTED, ALARM_OFF

__all__ = [
    "FallEvent",
    "FallEventManager",
    "EVENT_STATUS_NEW",
    "EVENT_STATUS_ACKNOWLEDGED",
    "EVENT_STATUS_RESOLVED",
]

EVENT_STATUS_NEW = "NEW"
EVENT_STATUS_ACKNOWLEDGED = "ACKNOWLEDGED"
EVENT_STATUS_RESOLVED = "RESOLVED"


@dataclass
class FallEvent:
    id: str
    timestamp: str
    event_type: str
    posture: Optional[str]
    confidence: float
    status: str
    created_at: str
    hip_y: Optional[float] = None
    torso_y: Optional[float] = None
    hip_drop: Optional[float] = None
    torso_drop: Optional[float] = None
    torso_angle: Optional[float] = None
    acknowledged_at: Optional[str] = None
    resolved_at: Optional[str] = None

    @property
    def time_str(self) -> str:
        """Return HH:MM:SS from timestamp if available."""
        if " " in self.timestamp:
            return self.timestamp.split(" ")[-1]
        if "T" in self.timestamp:
            return self.timestamp.split("T")[-1].split(".")[0]
        return self.timestamp


class FallEventManager:
    """Manages fall event records, SQLite persistence, and alert lifecycle."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        alert_manager: Optional[AlertManager] = None,
    ) -> None:
        if db_path is None:
            db_path = Path(__file__).resolve().parent.parent / "data" / "fall_events.db"
        self.db_path: Path = Path(db_path)
        self.alert_manager: AlertManager = alert_manager or AlertManager()
        self._active_event: Optional[FallEvent] = None
        self._last_event_counter: int = 0

        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Create fall_events table if not exists and load current max event ID."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS fall_events (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    posture TEXT,
                    confidence REAL,
                    status TEXT NOT NULL,
                    hip_y REAL,
                    torso_y REAL,
                    hip_drop REAL,
                    torso_drop REAL,
                    torso_angle REAL,
                    created_at TEXT NOT NULL,
                    acknowledged_at TEXT,
                    resolved_at TEXT
                );
                """
            )
            # Find the highest existing event counter
            cursor.execute("SELECT id FROM fall_events")
            rows = cursor.fetchall()
            max_id = 0
            for row in rows:
                match = re.search(r"FALL-(\d+)", str(row[0]))
                if match:
                    max_id = max(max_id, int(match.group(1)))
            self._last_event_counter = max_id
            conn.commit()

    def _generate_event_id(self) -> str:
        self._last_event_counter += 1
        return f"FALL-{self._last_event_counter:04d}"

    @property
    def active_event(self) -> Optional[FallEvent]:
        return self._active_event

    def update(
        self,
        movement: Any,
        posture: Optional[Any] = None,
    ) -> Optional[FallEvent]:
        """Update event manager from current frame's movement and posture results.

        If a confirmed fall is detected and no active event exists, creates exactly
        one event and starts the alarm. If an active event already exists, prevents
        duplicates.
        """
        is_fall_confirmed = getattr(movement, "fall_confirmed", False)

        # If person has recovered (fall_confirmed is False), and active event was resolved,
        # we can clear the active event latch so future falls can trigger.
        if not is_fall_confirmed and self._active_event is not None:
            if self._active_event.status == EVENT_STATUS_RESOLVED:
                self._active_event = None

        if not is_fall_confirmed:
            return self._active_event

        # Confirmed fall is active!
        if self._active_event is not None:
            # Event already created for this fall instance; prevent duplicates
            return self._active_event

        # Genuinely new confirmed fall event
        now = datetime.now()
        timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")
        created_at_iso = now.isoformat()
        event_id = self._generate_event_id()

        posture_label = None
        if posture is not None:
            if hasattr(posture, "label"):
                posture_label = posture.label if getattr(posture, "valid", True) else None
            elif isinstance(posture, str):
                posture_label = posture

        confidence = float(getattr(movement, "confidence", 1.0))
        hip_y = getattr(movement, "hip_y", None)
        torso_y = getattr(movement, "torso_y", None)
        hip_drop = getattr(movement, "hip_drop", None)
        torso_drop = getattr(movement, "torso_drop", None)
        torso_angle = getattr(movement, "torso_angle_deg", None)

        event = FallEvent(
            id=event_id,
            timestamp=timestamp_str,
            event_type="FALL-LIKE EVENT",
            posture=posture_label,
            confidence=confidence,
            status=EVENT_STATUS_NEW,
            created_at=created_at_iso,
            hip_y=hip_y,
            torso_y=torso_y,
            hip_drop=hip_drop,
            torso_drop=torso_drop,
            torso_angle=torso_angle,
        )

        # Persist to SQLite
        self._insert_event(event)
        self._active_event = event

        # Trigger audible alarm
        self.alert_manager.start_alarm()

        return self._active_event

    def _insert_event(self, event: FallEvent) -> None:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO fall_events (
                    id, timestamp, event_type, posture, confidence,
                    status, hip_y, torso_y, hip_drop, torso_drop,
                    torso_angle, created_at, acknowledged_at, resolved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.id,
                    event.timestamp,
                    event.event_type,
                    event.posture,
                    event.confidence,
                    event.status,
                    event.hip_y,
                    event.torso_y,
                    event.hip_drop,
                    event.torso_drop,
                    event.torso_angle,
                    event.created_at,
                    event.acknowledged_at,
                    event.resolved_at,
                ),
            )
            conn.commit()

    def _update_event_in_db(self, event: FallEvent) -> None:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE fall_events
                SET status = ?, acknowledged_at = ?, resolved_at = ?
                WHERE id = ?
                """,
                (event.status, event.acknowledged_at, event.resolved_at, event.id),
            )
            conn.commit()

    def acknowledge_current(self) -> Optional[FallEvent]:
        """Acknowledge active event (NEW -> ACKNOWLEDGED).

        Mutes/stops audible alarm while preserving event history.
        """
        if self._active_event is None:
            return None

        if self._active_event.status == EVENT_STATUS_NEW:
            self._active_event.status = EVENT_STATUS_ACKNOWLEDGED
            self._active_event.acknowledged_at = datetime.now().isoformat()
            self._update_event_in_db(self._active_event)

        # Mute alarm upon acknowledgement
        self.alert_manager.mute_alarm()
        return self._active_event

    def resolve_current(self) -> Optional[FallEvent]:
        """Resolve active event (ACKNOWLEDGED / NEW -> RESOLVED).

        Stops audible alarm and records resolution timestamp.
        """
        if self._active_event is None:
            return None

        if self._active_event.status != EVENT_STATUS_RESOLVED:
            self._active_event.status = EVENT_STATUS_RESOLVED
            self._active_event.resolved_at = datetime.now().isoformat()
            self._update_event_in_db(self._active_event)

        # Stop alarm completely
        self.alert_manager.stop_alarm()
        return self._active_event

    def close_alert(self) -> Optional[FallEvent]:
        """Close and silence active alert immediately, resolving and resetting."""
        ev = self.resolve_current()
        self.reset()
        return ev

    def reset(self) -> None:
        """Reset the current alert and fall state to monitor for a future fall."""
        self.alert_manager.reset()
        self._active_event = None

    def get_recent_events(self, limit: int = 5) -> List[FallEvent]:
        """Fetch the most recent fall events from the database."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, timestamp, event_type, posture, confidence,
                       status, hip_y, torso_y, hip_drop, torso_drop,
                       torso_angle, created_at, acknowledged_at, resolved_at
                FROM fall_events
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = cursor.fetchall()

        events: List[FallEvent] = []
        for row in rows:
            events.append(
                FallEvent(
                    id=row["id"],
                    timestamp=row["timestamp"],
                    event_type=row["event_type"],
                    posture=row["posture"],
                    confidence=row["confidence"],
                    status=row["status"],
                    hip_y=row["hip_y"],
                    torso_y=row["torso_y"],
                    hip_drop=row["hip_drop"],
                    torso_drop=row["torso_drop"],
                    torso_angle=row["torso_angle"],
                    created_at=row["created_at"],
                    acknowledged_at=row["acknowledged_at"],
                    resolved_at=row["resolved_at"],
                )
            )
        return events
