"""Persistent workspace activity tracker recording real user and document events."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import threading
from typing import List

logger = logging.getLogger("docupilot.activity_service")


@dataclass(frozen=True)
class ActivityEvent:
    """Represents a single real workspace event."""

    timestamp: str
    action: str
    target: str
    detail: str
    status: str = "success"  # "success", "warning", "info", "error"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ActivityEvent":
        return cls(
            timestamp=str(data.get("timestamp", "")),
            action=str(data.get("action", "")),
            target=str(data.get("target", "")),
            detail=str(data.get("detail", "")),
            status=str(data.get("status", "info")),
        )


class ActivityService:
    """Thread-safe JSON-backed activity log (keeps latest 100 real events)."""

    def __init__(self, log_file: Path | str, max_events: int = 100) -> None:
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.max_events = max_events
        self._lock = threading.RLock()
        if not self.log_file.exists():
            self._write_events([])

    def _read_events(self) -> List[ActivityEvent]:
        with self._lock:
            if not self.log_file.exists():
                return []
            try:
                raw = self.log_file.read_text(encoding="utf-8").strip()
                if not raw:
                    return []
                items = json.loads(raw)
                return [ActivityEvent.from_dict(item) for item in items if isinstance(item, dict)]
            except Exception as exc:
                logger.warning("Could not read activity log '%s': %s", self.log_file, exc)
                return []

    def _write_events(self, events: List[ActivityEvent]) -> None:
        with self._lock:
            temp_path = self.log_file.with_suffix(".tmp")
            temp_path.write_text(
                json.dumps([e.to_dict() for e in events], indent=2),
                encoding="utf-8",
            )
            os.replace(temp_path, self.log_file)

    def record(
        self,
        action: str,
        target: str,
        detail: str,
        status: str = "success",
    ) -> ActivityEvent:
        """Append a real workspace event and persist atomically."""
        event = ActivityEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            action=action,
            target=target,
            detail=detail,
            status=status,
        )
        with self._lock:
            events = self._read_events()
            events.insert(0, event)
            self._write_events(events[: self.max_events])
        return event

    def list_recent(self, limit: int = 15) -> List[ActivityEvent]:
        """Return newest real workspace events."""
        return self._read_events()[: max(1, limit)]
