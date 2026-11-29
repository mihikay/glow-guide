"""Lightweight request tracing.

Every request gets a trace: an ordered list of spans (query parsing, each tool call, generation,
verification) with timings and the key inputs and outputs. Traces are returned by the API, shown
in the demo app, and appended to traces/YYYY-MM-DD.jsonl. The span format (name, start, duration,
attributes) maps one-to-one onto OpenTelemetry spans, so exporting to a tracing backend later is a
small adapter, not a rewrite.
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class Span:
    name: str
    start_ms: float
    duration_ms: float = 0.0
    attributes: dict = field(default_factory=dict)


@dataclass
class Trace:
    question: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    spans: list[Span] = field(default_factory=list)
    _t0: float = field(default_factory=time.perf_counter, repr=False)

    @contextmanager
    def span(self, name: str, **attributes):
        s = Span(name=name, start_ms=round((time.perf_counter() - self._t0) * 1000, 1), attributes=dict(attributes))
        t = time.perf_counter()
        try:
            yield s.attributes
        except Exception as e:  # record the failure, then let it propagate
            s.attributes["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            s.duration_ms = round((time.perf_counter() - t) * 1000, 1)
            self.spans.append(s)

    @property
    def total_ms(self) -> float:
        return round((time.perf_counter() - self._t0) * 1000, 1)

    def to_dict(self) -> dict:
        return {"trace_id": self.trace_id, "started_at": self.started_at, "question": self.question,
                "total_ms": self.total_ms, "spans": [asdict(s) for s in self.spans]}

    def save(self, trace_dir: Path) -> None:
        try:
            trace_dir.mkdir(parents=True, exist_ok=True)
            day = self.started_at[:10]
            with open(trace_dir / f"{day}.jsonl", "a") as f:
                f.write(json.dumps(self.to_dict(), default=str) + "\n")
        except OSError:
            pass  # tracing must never break a request


def find_trace(trace_dir: Path, trace_id: str) -> dict | None:
    for path in sorted(trace_dir.glob("*.jsonl"), reverse=True):
        with open(path) as f:
            for line in f:
                if trace_id in line:
                    d = json.loads(line)
                    if d.get("trace_id") == trace_id:
                        return d
    return None
