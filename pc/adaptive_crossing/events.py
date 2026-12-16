"""Append-only JSONL event log.

Everything the system decides or observes goes through here, which is what makes
the metrics in ``metrics.py`` reproducible from a file rather than from memory.
Two timestamps per record on purpose:

* ``ts``   — process monotonic seconds; the only clock safe for intervals.
* ``wall`` — ISO-8601 local time; for lining a run up with a video or a classroom clock.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any


class EventLog:
    """Writes one JSON object per line, flushed immediately.

    Immediate flush matters: a demo run gets killed with Ctrl-C or a pulled power
    lead, and an unflushed buffer would lose exactly the last few seconds around the
    event we care about.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8")

    def write(self, event_type: str, /, **fields: Any) -> None:
        record = {
            "t": event_type,
            "ts": round(time.monotonic(), 4),
            "wall": datetime.now().isoformat(timespec="milliseconds"),
        }
        record.update(fields)
        self._fh.write(json.dumps(record, default=_jsonable) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> EventLog:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def _jsonable(value: Any) -> Any:
    """Numpy scalars and arrays appear all over the vision path."""
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def read_events(path: str | Path) -> list[dict]:
    """Load a session log, skipping any truncated final line."""
    events: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events
