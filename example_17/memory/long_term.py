"""
long_term.py: LongTermMemory, the one class the API uses.

    before the agent runs:   recall(user_id, question)            -> lines for the prompt
    after a good reply:      remember(user_id, question, answer)  -> what was added / updated / forgotten
    for the customer:        memories(user_id), forget(user_id, id), forget_user(user_id)

    recall = PROFILE facts (identity, preference, context: always, they are few and almost always useful)
           + other facts that are SIMILAR to the question (goal, ...)

Why the profile is always loaded: "Where is my order?" is not similar to "The customer prefers
replies in Hindi.", yet the preference should change the answer. Similarity alone would miss it
(Chapter 11, section 11.3).

Every step is protected: an embedding or database error means "no memory this time", never a
failed reply.
"""
import logging
from dataclasses import dataclass, field

from .extractor import MemoryExtractor
from .pii import redact_pii
from .store import MemoryRecord, MemoryStore

log = logging.getLogger("shopeasy.memory")
PROFILE = ("identity", "preference", "context")


@dataclass
class MemoryReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    forgotten: list[int] = field(default_factory=list)
    pii_removed: list[str] = field(default_factory=list)   # kinds only, never values
    rejected: list[str] = field(default_factory=list)
    error: str = ""


class LongTermMemory:
    def __init__(self, store: MemoryStore, embedder, extractor: MemoryExtractor,
                 max_profile: int = 8, max_similar: int = 3, min_score: float = 0.35):
        self.store, self.embedder, self.extractor = store, embedder, extractor
        self.max_profile, self.max_similar, self.min_score = max_profile, max_similar, min_score

    # ------------------------------------------------ before the agent runs
    def recall(self, user_id: str, question: str) -> list[MemoryRecord]:
        try:
            profile = self.store.current(user_id, PROFILE)[: self.max_profile]
            vector = self.embedder.embed([redact_pii(question)[0]])[0]
            similar = [m for m in self.store.search(user_id, vector, self.embedder.model, self.max_similar + 10,
                                                    self.min_score)
                       if m.category not in PROFILE][: self.max_similar]
            return profile + similar
        except Exception as error:                          # noqa: BLE001 - no memory is better than no reply
            log.warning("recall failed for %s: %s", user_id, type(error).__name__)
            return []

    # ------------------------------------------------ after a good reply
    def remember(self, user_id: str, question: str, answer: str) -> MemoryReport:
        report = MemoryReport()
        try:
            question, found_q = redact_pii(question)
            answer, found_a = redact_pii(answer)
            report.pii_removed = sorted(set(found_q + found_a))
            known = {m.id: m.text for m in self.store.current(user_id)}
            update = self.extractor.extract(question, answer, known)
            report.rejected = update.rejected
            for memory_id in update.forget:
                if self.store.delete(user_id, memory_id):
                    report.forgotten.append(memory_id)
            for fact in update.facts:
                if fact["replaces"] in report.forgotten:
                    continue
                vector = self.embedder.embed([fact["text"]])[0]
                new_id, created = self.store.add(user_id, fact["text"], fact["category"], vector, self.embedder.model)
                if created and fact["replaces"] is not None:
                    self.store.supersede(user_id, fact["replaces"], new_id)
                    report.updated.append(fact["text"])
                elif created:
                    report.added.append(fact["text"])
        except Exception as error:                          # noqa: BLE001 - the customer already has the answer
            log.exception("remember failed for %s", user_id)
            report.error = type(error).__name__
        return report

    # ------------------------------------------------ the customer's own controls
    def memories(self, user_id: str) -> list[MemoryRecord]:
        return self.store.current(user_id)

    def forget(self, user_id: str, memory_id: int) -> bool:
        return self.store.delete(user_id, memory_id)

    def forget_user(self, user_id: str) -> int:
        return self.store.delete_user(user_id)
