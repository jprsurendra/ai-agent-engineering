"""
tracer.py: record WHAT the agent did, step by step, with timings. (Observability)

When an agent gives a wrong answer, the question is always: which step went wrong?
Did the LLM pick the wrong tool? Pass a wrong argument? Get a good tool result and
then ignore it? A TRACE answers that. It is a tree of SPANS:

    trace  "C04: What was our revenue in the last 30 days?"        2.41 s
    ├── llm   send_prompt     1.32 s   tokens in 812 / out 21
    ├── tool  sales_summary   0.01 s   ok
    └── llm   send_prompt     1.08 s   tokens in 871 / out 34

Every span has: kind (agent / llm / tool), name, duration, status (ok / error),
and attributes (anything useful: arguments, result preview, token counts).

Each finished trace is saved as one JSON-lines file in traces/ (one span per line),
so you can look at it later:  python3 main.py --show-trace <trace_id>

This is the same idea as OpenTelemetry, LangSmith or Langfuse, in ~100 lines.
In production you would send the spans to one of those tools instead of files.

How the parent of a span is found: a ContextVar holds the "current span".
A ContextVar is like a global variable, but separate for each async task and
each thread, so parallel work does not mix up its parents.
"""
import json
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_current_span: ContextVar["Span | None"] = ContextVar("current_span", default=None)


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    kind: str                      # "agent", "llm" or "tool"
    name: str
    started_at: float              # time.time() when it started
    duration_ms: float = 0.0
    status: str = "ok"             # "ok" or "error"
    error: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)


class Tracer:
    def __init__(self, folder: Path | None = None):
        """folder: where traces are saved as <trace_id>.jsonl. None = keep in memory only (tests)."""
        self.folder = Path(folder) if folder else None
        self.finished: dict[str, list[Span]] = {}          # trace_id -> spans

    @contextmanager
    def span(self, kind: str, name: str, **attributes):
        """
        with tracer.span("tool", "sales_summary", arguments={"days": 30}) as span:
            ...                                   # the work
            span.attributes["result"] = "..."     # add details while working

        A span opened while no span is active starts a NEW trace (it becomes the root).
        An exception inside marks the span as "error" and is raised again (we observe, we do not hide).
        """
        parent = _current_span.get()
        trace_id = parent.trace_id if parent else uuid.uuid4().hex[:12]
        span = Span(trace_id=trace_id, span_id=uuid.uuid4().hex[:8], parent_id=parent.span_id if parent else None,
                    kind=kind, name=name, started_at=time.time(), attributes=dict(attributes))
        token = _current_span.set(span)
        start = time.perf_counter()
        try:
            yield span
        except BaseException as error:
            span.status, span.error = "error", f"{type(error).__name__}: {error}"[:300]
            raise
        finally:
            span.duration_ms = round((time.perf_counter() - start) * 1000, 1)
            _current_span.reset(token)
            self.finished.setdefault(trace_id, []).append(span)
            if parent is None:                  # the root ended: the trace is complete
                self._save(trace_id)

    def spans(self, trace_id: str) -> list[Span]:
        """All spans of one trace, in start order. Reads the file if the trace is not in memory."""
        if trace_id not in self.finished and self.folder and (self.folder / f"{trace_id}.jsonl").exists():
            lines = (self.folder / f"{trace_id}.jsonl").read_text(encoding="utf-8").splitlines()
            self.finished[trace_id] = [Span(**json.loads(line)) for line in lines if line.strip()]
        return sorted(self.finished.get(trace_id, []), key=lambda span: span.started_at)

    def _save(self, trace_id: str) -> None:
        if not self.folder:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        with open(self.folder / f"{trace_id}.jsonl", "w", encoding="utf-8") as file:
            for span in self.spans(trace_id):
                file.write(json.dumps(asdict(span), default=str) + "\n")


def preview(text: Any, limit: int = 200) -> str:
    """Short, one-line version of a long text for span attributes."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."
