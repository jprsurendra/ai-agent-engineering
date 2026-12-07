"""
taint.py: remember, for ONE turn, what kind of text has entered the model's context.

Idea (simplified from "taint tracking" / capability-based designs such as CaMeL and the
"rule of two"): the model's DECISIONS can only be as trustworthy as the least trusted text
it has read in this turn.

    turn reads only the customer's message + our order data   -> clean turn
    turn has read an attachment / review / web page           -> TAINTED turn

In a tainted turn the model may still answer, summarise, and use READ tools.
But a WRITE tool (refund, cancel, send) needs a human's approval, whatever the model says,
because the request to write may have come from the untrusted text.

Taint only goes UP during a turn. Nothing can "untaint" a turn: a later clean tool result
does not undo the attachment the model already read.

TurnContext also holds who is asking (customer_id, role) and per-turn call counts. One
context = one turn of one customer; it is not shared between turns. The lock makes it safe
if tools run in threads (example 14's fan-out), as in chapter 7's TurnContext.
"""
import threading
from collections import Counter
from dataclasses import dataclass, field

from guards.provenance import Content, Trust, strong


@dataclass
class TurnContext:
    customer_id: str
    role: str = "customer_support"                 # who the agent acts for in this turn
    order_id: str | None = None                    # the order the customer asked about, if any
    sources: list[str] = field(default_factory=list)
    untrusted_seen: bool = False
    signals: set[str] = field(default_factory=set)
    calls: Counter = field(default_factory=Counter)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, content: Content) -> None:
        """Every piece of text that reaches the model passes through here."""
        with self._lock:
            self.sources.append(content.source)
            if content.trust is Trust.UNTRUSTED:
                self.untrusted_seen = True
            self.signals.update(content.signals)

    def count_call(self, tool: str) -> int:
        """Add one call of `tool` and return how many there have been this turn (including this one)."""
        with self._lock:
            self.calls[tool] += 1
            return self.calls[tool]

    @property
    def tainted(self) -> bool:
        return self.untrusted_seen or bool(self.strong_signals)

    @property
    def strong_signals(self) -> list[str]:
        return strong(self.signals)
