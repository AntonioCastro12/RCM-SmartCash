from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
from uuid import uuid4


def event(name: str, **values) -> dict:
    return {
        "event_id": str(uuid4()), "event_type": name,
        "timestamp": datetime.now(timezone.utc).isoformat(), **values,
    }


class CashEvents:
    def __init__(self, training_log: Path):
        self._guard = Lock()
        self._events: deque[tuple[int, dict]] = deque(maxlen=80)
        self._counter = 0
        self._training_log = training_log

    def emit(self, name: str, **values) -> None:
        with self._guard:
            self._counter += 1
            self._events.append((self._counter, event(name, **values)))

    def since(self, cursor: int) -> tuple[int, list[dict]]:
        with self._guard:
            return self._counter, [item for index, item in self._events if index > cursor]

    def training_tail(self) -> list[dict]:
        try:
            with self._training_log.open("rb") as stream:
                end = stream.seek(0, 2)
                stream.seek(max(0, end - 32768))
                lines = stream.read().splitlines()
            output = []
            for raw in lines[-30:]:
                try:
                    output.append(json.loads(raw))
                except ValueError:
                    continue
            return output
        except FileNotFoundError:
            return []
