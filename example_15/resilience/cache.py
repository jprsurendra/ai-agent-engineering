"""
cache.py: remember LLM replies, so the SAME request is not paid for twice.

Key   = a hash of everything that decides the reply: model, system prompt,
        conversation, user message, temperature.
Value = the reply text and its token usage.

Rules that keep a cache SAFE:
    - only cache temperature 0 requests (higher temperature = the user expects variety)
    - entries expire (ttl_seconds): data behind the answers changes (an order gets delivered)
    - limited size: the least recently used entry is dropped first (LRU)
    - never cache errors

Why the hit rate is often higher than you think in agents: the FIRST step of
many questions is identical (same prompt + same question -> same tool choice).

This cache lives in memory and is lost on restart. With several server
processes you would use Redis (same idea: key -> value with a TTL).
"""
import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable


class ResponseCache:
    def __init__(self, max_entries: int = 500, ttl_seconds: float = 600.0,
                 clock: Callable[[], float] = time.monotonic):
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.clock = clock
        self._entries: OrderedDict[str, tuple[float, str, dict]] = OrderedDict()   # key -> (stored_at, reply, usage)
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    @staticmethod
    def make_key(model: str, system_prompt: str, user_message: str, temperature: float,
                 conversation_history: list[dict] | None) -> str:
        payload = json.dumps([model, system_prompt, conversation_history or [], user_message, temperature],
                             ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> tuple[str, dict] | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or self.clock() - entry[0] > self.ttl_seconds:
                self._entries.pop(key, None)
                self.misses += 1
                return None
            self._entries.move_to_end(key)          # recently used -> keep longer
            self.hits += 1
            return entry[1], entry[2]

    def put(self, key: str, reply: str, usage: dict) -> None:
        with self._lock:
            self._entries[key] = (self.clock(), reply, dict(usage))
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)   # drop the least recently used

    def __len__(self) -> int:
        return len(self._entries)
