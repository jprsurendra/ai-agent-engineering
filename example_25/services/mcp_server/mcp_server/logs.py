"""
logs.py: one JSON object per log line, on stdout, for `docker compose logs` and any log shipper.

    {"ts": "2026-12-11T06:31:02.114Z", "level": "INFO", "service": "agent-api", "logger": "agent_api",
     "msg": "request", "request_id": "7e2699e6fef64e34", "method": "POST", "path": "/v1/ask",
     "status": 200, "duration_ms": 412.5}

trace_id is the OpenTelemetry trace of the current span (part 3), so a log line leads straight
to its trace in Jaeger, and a trace to its log lines.

request_id comes from a context variable that the request middleware sets, so EVERY line
written while serving a request carries it, without passing it around. The same id travels
to mcp-server in the X-Request-ID header, so one request can be followed across services:

    docker compose logs | grep 7e2699e6fef64e34

Redaction is a last line of defence: e-mail addresses, Indian mobile numbers, bearer tokens
and API keys are masked in every message and field, even if some code logs them by mistake.
(This file is the same in both services: each image stays self-contained.)
"""
import json
import logging
import re
import sys
from contextvars import ContextVar
from datetime import UTC, datetime

from .telemetry import trace_id

REQUEST_ID: ContextVar[str] = ContextVar("request_id", default="-")
VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

REDACTIONS = [
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer [redacted]"),
    (re.compile(r"\b(?:sk|se)-[A-Za-z0-9_-]{12,}"), "[key]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[email]"),
    (re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)"), "[phone]"),
]
STANDARD = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName"}


def redact(value):
    if isinstance(value, str):
        for pattern, replacement in REDACTIONS:
            value = pattern.sub(replacement, value)
    return value


class JsonFormatter(logging.Formatter):
    def __init__(self, service: str):
        super().__init__()
        self.service = service

    def format(self, record: logging.LogRecord) -> str:
        data = {"ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                "level": record.levelname, "service": self.service, "logger": record.name,
                "msg": redact(record.getMessage()), "request_id": REQUEST_ID.get(), "trace_id": trace_id()}
        data.update({key: redact(value) for key, value in vars(record).items() if key not in STANDARD})
        if record.exc_info and record.exc_info[0] is not None:
            data["error"] = redact(f"{record.exc_info[0].__name__}: {record.exc_info[1]}")
        return json.dumps(data, default=str)


def setup(service: str, level: str = "info") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter(service))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers[:] = []
        logging.getLogger(name).propagate = True
    logging.getLogger("uvicorn.access").disabled = True       # we log one access line ourselves, with the id
    logging.getLogger("httpx2").setLevel(logging.WARNING)


def request_id_from(header: str | None, new: str) -> str:
    """Accept a caller's id only if it is safe to put in logs (no newlines, no JSON tricks)."""
    return header if header and VALID_REQUEST_ID.match(header) else new
