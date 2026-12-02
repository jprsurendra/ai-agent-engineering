"""
conversation_memory.py: remembers the recent conversation with ONE customer.

WHY?
    Without memory every message is a brand-new conversation:
        Customer: My parcel has not arrived.
        Agent   : Please share your order id.
        Customer: ORD-100001                <- "ORD-100001" what? The agent has no idea.

    With memory, the agent sees the earlier messages and understands
    that ORD-100001 is the order whose parcel has not arrived.

WHAT IS STORED (and what is NOT):
    stored     : what the customer wrote, and the agent's final reply
    NOT stored : raw tool results such as "ORD-100001: shipped, arriving 04 Dec"

    Tool results go stale (a status changes, a date passes). If they stayed in
    memory, the LLM could repeat old data as if it were still true. The agent's
    final reply already contains the useful part in normal words.

ONE MEMORY PER CUSTOMER:
    Never share a memory object between two customers, or one customer's
    conversation would leak into the other's.
"""


class ConversationMemory:
    """Keeps the last `max_messages` messages (one customer turn = 2 messages)."""

    def __init__(self, max_messages: int = 10):
        if max_messages < 2:
            raise ValueError("max_messages must be at least 2 (one user + one assistant message)")
        self.max_messages = max_messages
        self.messages: list[dict] = []

    def add_turn(self, user_message: str, assistant_reply: str):
        """Store one exchange, then drop the oldest messages if we are over the limit."""
        self.messages.append({"role": "user", "content": user_message})
        self.messages.append({"role": "assistant", "content": assistant_reply})
        self.messages = self.messages[-self.max_messages:]  # keep only the newest

    def recent_messages(self, count: int | None = None) -> list[dict]:
        """
        The newest `count` messages (all if None), oldest first.
        Never starts with an assistant message, so the LLM never sees an answer
        whose question was cut off.
        """
        recent = self.messages[-count:] if count else list(self.messages)
        if recent and recent[0]["role"] == "assistant":
            recent = recent[1:]
        return recent

    def as_text(self, count: int | None = None) -> str:
        """The recent conversation as plain text, e.g. 'Customer: ...\\nAgent: ...'."""
        speaker = {"user": "Customer", "assistant": "Agent"}
        return "\n".join(f"{speaker[m['role']]}: {m['content']}" for m in self.recent_messages(count))

    def clear(self):
        self.messages = []
