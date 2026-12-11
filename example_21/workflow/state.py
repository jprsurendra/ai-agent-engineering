"""
state.py: everything one customer turn needs to continue later, as plain JSON-safe data.

Saved after every step (a checkpoint) and when the turn pauses for a person. Nothing here is
a live object: no model client, no database connection, no lock. That is what makes it
possible to resume in another process: rebuild the live objects, load this, continue.

    customer_text   already redacted (PII never reaches the database in clear text)
    nonce, canary   the SAME fence nonce and canary as before the pause, so the prompt and
                    the output guard behave exactly as if nobody had waited
    context         TurnContext.snapshot(): sources, taint, signals, per-turn call counts
    pending         the tool call waiting for a person: tool, validated args, approval key
"""
from dataclasses import dataclass, field, fields


@dataclass
class TurnState:
    customer_id: str
    order_id: str | None
    customer_text: str
    nonce: str
    canary: str
    step: int = 0
    steps_log: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    context: dict = field(default_factory=dict)
    pending: dict | None = None
    final_status: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "TurnState":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})
