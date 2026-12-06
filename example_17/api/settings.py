"""settings.py: every setting of the web API in one place, read from the environment (.env)."""
import os
from dataclasses import dataclass


def _number(name: str, default: float) -> float:
    value = os.environ.get(name, "").strip()
    return float(value) if value else default


@dataclass(frozen=True)
class Settings:
    api_token: str = ""                     # "" = no authentication (only for local use!)
    max_concurrent_runs: int = 2            # agent runs at the same time (Ollama on a CPU: keep it small)
    queue_timeout_seconds: float = 20.0     # how long a request may wait for a free slot -> else 503
    requests_per_minute: int = 10           # per session / client -> else 429
    session_ttl_seconds: float = 1800.0     # a session is forgotten after 30 min without messages
    max_sessions: int = 1000
    max_turns_kept: int = 6                 # earlier question/answer pairs sent to the agent
    max_message_chars: int = 2000
    memory_db: str = "memory.db"            # example 17: SQLite file of long-term memory; "" = memory off
    embed_model: str = "nomic-embed-text"   # example 17: embedding model on Ollama

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            api_token=os.environ.get("API_TOKEN", "").strip(),
            max_concurrent_runs=int(_number("MAX_CONCURRENT_RUNS", 2)),
            queue_timeout_seconds=_number("QUEUE_TIMEOUT_SECONDS", 20),
            requests_per_minute=int(_number("REQUESTS_PER_MINUTE", 10)),
            session_ttl_seconds=_number("SESSION_TTL_SECONDS", 1800),
            memory_db=os.environ.get("MEMORY_DB", "memory.db").strip(),
            embed_model=os.environ.get("EMBED_MODEL", "nomic-embed-text").strip() or "nomic-embed-text",
        )
