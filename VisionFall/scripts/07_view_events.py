"""VisionFall Phase 5: View and manage stored fall events in SQLite.

Usage:
    python scripts/07_view_events.py
    python scripts/07_view_events.py --test-alarm
    python scripts/07_view_events.py --clear
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visionfall.alert_manager import AlertManager
from visionfall.fall_event_manager import FallEventManager


def main() -> int:
    parser = argparse.ArgumentParser(description="VisionFall Phase 5 Event Log Viewer")
    parser.add_argument("--db", default=None, help="Path to fall_events.db")
    parser.add_argument("--test-alarm", action="store_true", help="Play alarm.wav for 3 seconds to test audio output")
    parser.add_argument("--clear", action="store_true", help="Clear all stored fall events from database")
    args = parser.parse_args()

    event_mgr = FallEventManager(db_path=args.db)

    if args.test_alarm:
        print(f"Testing audible alarm from {event_mgr.alert_manager.sound_path}...")
        ok = event_mgr.alert_manager.start_alarm()
        if not ok:
            print(f"Failed to play alarm: {event_mgr.alert_manager.last_error}")
            return 1
        print("Alarm playing for 3 seconds...")
        time.sleep(3.0)
        event_mgr.alert_manager.stop_alarm()
        print("Alarm stopped successfully.")
        return 0

    if args.clear:
        confirm = input("Are you sure you want to delete all stored fall events? [y/N]: ")
        if confirm.strip().lower() == "y":
            with event_mgr._get_connection() as conn:
                conn.execute("DELETE FROM fall_events")
                conn.commit()
            print("All fall events deleted.")
        else:
            print("Operation canceled.")
        return 0

    events = event_mgr.get_recent_events(limit=50)
    print("=" * 80)
    print(f"VisionFall Event Log: {event_mgr.db_path} ({len(events)} events shown)")
    print("=" * 80)

    if not events:
        print("No fall events recorded yet.")
        print("=" * 80)
        return 0

    header = f"{'Event ID':<12} {'Timestamp':<20} {'Posture':<12} {'Conf':<6} {'Status':<14} {'Acknowledged':<12} {'Resolved':<12}"
    print(header)
    print("-" * 80)

    for ev in events:
        ack_str = ev.acknowledged_at.split("T")[-1][:8] if ev.acknowledged_at else "--"
        res_str = ev.resolved_at.split("T")[-1][:8] if ev.resolved_at else "--"
        posture_str = ev.posture or "UNKNOWN"
        print(f"{ev.id:<12} {ev.timestamp:<20} {posture_str:<12} {ev.confidence:<6.2f} {ev.status:<14} {ack_str:<12} {res_str:<12}")

    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
