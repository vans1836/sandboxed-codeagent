"""Observability: every event of a run is written as one JSON line to runs/<id>/trace.jsonl."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Protocol


class EventSink(Protocol):
    def emit(self, event: str, **data) -> None: ...


class JsonlTracer:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._f = path.open("a", encoding="utf-8")

    def emit(self, event: str, **data) -> None:
        self._f.write(json.dumps({"ts": round(time.time(), 3), "event": event, **data}, default=str) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


class MultiSink:
    def __init__(self, sinks: list[EventSink]):
        self.sinks = sinks

    def emit(self, event: str, **data) -> None:
        for s in self.sinks:
            s.emit(event, **data)


class NullSink:
    def emit(self, event: str, **data) -> None:
        pass


def preview(value, limit: int = 300):
    """Shorten long strings (file bodies) before they go into the trace."""
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + f"... [{len(value)} chars]"
    if isinstance(value, dict):
        return {k: preview(v, limit) for k, v in value.items()}
    if isinstance(value, list):
        return [preview(v, limit) for v in value]
    return value
