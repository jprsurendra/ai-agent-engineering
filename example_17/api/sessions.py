"""
sessions.py: one conversation per user, kept in memory.

    POST /sessions            -> a new random session id (the SERVER chooses it)
    POST /chat {session_id}   -> the agent sees the last few turns of THIS session only

Design rules:
    - session ids come from secrets.token_urlsafe(): long and unguessable. An unknown id
      is an error (404), not a new session, so nobody can pick a session id for someone else.
    - only the user's messages and the FINAL answers are kept (not tool steps): enough
      context for follow-ups, little text to resend (same rule as example 05)
    - the last max_turns_kept pairs only: long chats would make every prompt huge
    - sessions expire after inactivity and the store has a maximum size: memory stays bounded
    - one lock per session: if the same user sends two messages at once (two browser tabs),
      the second waits, so the turns stay in order

Example 17:
    - a session may belong to a customer (user_id). Another customer can not use it (403 in app.py).
    - turns that fall out of the window are RETURNED by add_turn(), so app.py can fold them into
      session.summary instead of losing them.

Limit: memory belongs to ONE process. With several API processes (uvicorn --workers 4)
a user's next request may land in another process. Then the store must be shared: Redis.
"""
import asyncio
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class Session:
    session_id: str
    created_at: float
    last_seen: float
    turns: list[dict] = field(default_factory=list)       # [{"role": "user"|"assistant", "content": ...}]
    user_id: str | None = None                            # example 17: None = anonymous (no long-term memory)
    summary: str = ""                                     # example 17: the older turns, summarised
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)


class SessionStore:
    def __init__(self, max_sessions: int = 1000, ttl_seconds: float = 1800.0, max_turns_kept: int = 6,
                 clock: Callable[[], float] = time.monotonic):
        self.max_sessions = max_sessions
        self.ttl_seconds = ttl_seconds
        self.max_turns_kept = max_turns_kept
        self.clock = clock
        self._sessions: dict[str, Session] = {}

    def create(self, user_id: str | None = None) -> Session:
        self._drop_expired()
        if len(self._sessions) >= self.max_sessions:          # full: forget the least recently used
            oldest = min(self._sessions.values(), key=lambda session: session.last_seen)
            del self._sessions[oldest.session_id]
        now = self.clock()
        session = Session(secrets.token_urlsafe(24), now, now, user_id=user_id)
        self._sessions[session.session_id] = session
        return session

    def get(self, session_id: str) -> Session | None:
        session = self._sessions.get(session_id)
        if session and self.clock() - session.last_seen > self.ttl_seconds:
            del self._sessions[session_id]
            return None
        if session:
            session.last_seen = self.clock()
        return session

    def delete(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None

    def add_turn(self, session: Session, question: str, answer: str) -> list[dict]:
        """Returns the turns that no longer fit (example 17: they go into the summary)."""
        session.turns += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        keep = 2 * self.max_turns_kept
        dropped, session.turns = session.turns[:-keep], session.turns[-keep:]
        return dropped

    def delete_user(self, user_id: str) -> int:
        """Example 17, "forget me": also end this customer's open conversations."""
        ids = [key for key, session in self._sessions.items() if session.user_id == user_id]
        for session_id in ids:
            del self._sessions[session_id]
        return len(ids)

    def __len__(self) -> int:
        return len(self._sessions)

    def _drop_expired(self) -> None:
        now = self.clock()
        for session_id in [key for key, s in self._sessions.items() if now - s.last_seen > self.ttl_seconds]:
            del self._sessions[session_id]
