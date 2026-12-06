"""
Tests for the memory package (example 17), without Ollama and without the web API.

    python3 -m pytest -q tests/test_memory.py
"""
import json

import numpy as np
import pytest

from memory import (ConversationSummarizer, HashingEmbedder, LongTermMemory, MemoryExtractor, MemoryStore,
                    redact_pii)
from memory.store import text_key


# ---------------- pii.py ----------------

@pytest.mark.parametrize("text, kind", [
    ("mail me at ravi.k@example.co.in", "email"),
    ("call 9876543210", "phone"),
    ("call +91 9876543210", "phone"),
    ("card 4111 1111 1111 1111", "card_number"),
    ("aadhaar 1234 5678 9012", "aadhaar"),
    ("PAN ABCDE1234F", "pan"),
    ("my password is hunter2", "secret"),
    ("otp: 482913", "secret"),
    ("key sk-abcdefghijklmnopqrstuv", "api_key"),
])
def test_pii_is_replaced_by_a_placeholder(text, kind):
    clean, found = redact_pii(text)
    assert f"[{kind}]" in clean and kind in found


def test_order_ids_and_cities_are_kept():
    clean, found = redact_pii("Where is ORD-100001? I live in Pune.")
    assert clean == "Where is ORD-100001? I live in Pune." and found == []


# ---------------- store.py ----------------

@pytest.fixture
def store(tmp_path):
    return MemoryStore(tmp_path / "memory.db")


def vec(text):
    return HashingEmbedder().embed([text])[0]


def test_same_fact_is_stored_once(store):
    first = store.add("ravi", "The customer prefers Hindi.", "preference", vec("hindi"), "m")
    second = store.add("ravi", "the customer prefers hindi", "preference", vec("hindi"), "m")
    assert first == (first[0], True) and second == (first[0], False)
    assert text_key("The customer prefers Hindi.") == "the customer prefers hindi"


def test_users_never_see_each_others_memories(store):
    memory_id, _ = store.add("ravi", "The customer lives in Pune.", "identity", vec("pune"), "m")
    assert store.current("priya") == []
    assert store.search("priya", vec("pune"), "m", 5, 0.0) == []
    assert store.delete("priya", memory_id) is False            # an id alone is not enough
    assert len(store.current("ravi")) == 1


def test_superseded_facts_are_hidden_but_kept(store):
    old, _ = store.add("ravi", "The customer lives in Pune.", "identity", vec("pune"), "m")
    new, _ = store.add("ravi", "The customer lives in Delhi.", "identity", vec("delhi"), "m")
    store.supersede("ravi", old, new)
    assert [m.text for m in store.current("ravi")] == ["The customer lives in Delhi."]
    assert store.delete_user("ravi") == 2                       # "forget me" removes the history too


def test_vectors_of_another_model_are_not_compared(store):
    store.add("ravi", "The customer likes running shoes.", "goal", vec("running shoes"), "model-a")
    assert store.search("ravi", vec("running shoes"), "model-b", 5, 0.0) == []
    assert store.search("ravi", vec("running shoes"), "model-a", 5, 0.0)[0].score > 0.9


def test_memories_survive_a_restart(tmp_path):
    MemoryStore(tmp_path / "m.db").add("ravi", "The customer lives in Pune.", "identity", vec("pune"), "m")
    assert [m.text for m in MemoryStore(tmp_path / "m.db").current("ravi")] == ["The customer lives in Pune."]


# ---------------- extractor.py ----------------

def parse(data, allowed=frozenset({7})):
    return MemoryExtractor(llm_client=None).parse(data if isinstance(data, str) else json.dumps(data), set(allowed))


def test_good_facts_pass():
    update = parse('<think>hmm</think>{"facts": [{"text": "The customer prefers replies in Hindi.", '
                   '"category": "preference", "replaces": 7}], "forget": [7]}')
    assert update.facts[0]["replaces"] == 7 and update.forget == [7] and update.rejected == []


@pytest.mark.parametrize("fact, problem", [
    ({"text": "Where is my order?", "category": "context"}, "question"),
    ({"text": "The customer's email is [email].", "category": "identity"}, "contains a placeholder"),
    ({"text": "The customer is religious.", "category": "sensitive"}, "category 'sensitive'"),
    ({"text": "ok", "category": "identity"}, "length"),
    ({"text": "The customer lives in Delhi.", "category": "identity", "replaces": 99}, "replaces id not shown: 99"),
])
def test_bad_facts_are_rejected(fact, problem):
    update = parse({"facts": [fact], "forget": []})
    assert update.facts == [] and update.rejected == [problem]


def test_forget_only_ids_that_were_shown():
    update = parse({"facts": [], "forget": [7, 12345]})
    assert update.forget == [7] and update.rejected == ["forget id not shown: 12345"]


def test_no_json_means_no_change():
    assert parse("Sure! I will remember that.").rejected == ["no JSON"]


# ---------------- summarizer.py ----------------

class OneReply:
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.messages = reply, error, []

    def send_prompt(self, system_prompt, user_message, **kwargs):
        self.messages.append(user_message)
        if self.error:
            raise self.error
        return self.reply


DROPPED = [{"role": "user", "content": "Where is ORD-100004? My phone is 9876543210."},
           {"role": "assistant", "content": "ORD-100004 was delivered."}]


def test_summary_is_made_from_redacted_text():
    llm = OneReply("<think>x</think>The customer asked about ORD-100004.")
    assert ConversationSummarizer(llm).update("", DROPPED) == "The customer asked about ORD-100004."
    assert "9876543210" not in llm.messages[0] and "[phone]" in llm.messages[0]


def test_summary_falls_back_when_the_llm_fails():
    summary = ConversationSummarizer(OneReply(error=TimeoutError())).update("Earlier: asked about returns.", DROPPED)
    assert summary.startswith("Earlier: asked about returns.") and "ORD-100004" in summary


def test_summary_has_a_maximum_size():
    assert len(ConversationSummarizer(OneReply("x" * 2000), max_chars=600).update("", DROPPED)) == 600


# ---------------- long_term.py ----------------

def make_memory(tmp_path, llm):
    return LongTermMemory(MemoryStore(tmp_path / "m.db"), HashingEmbedder(), MemoryExtractor(llm))


def test_profile_facts_are_recalled_even_when_not_similar(tmp_path):
    memory = make_memory(tmp_path, llm=None)
    memory.min_score = 0.2          # the threshold belongs to the embedding model: calibrate it (Chapter 11)
    for text, category in [("The customer prefers replies in Hindi.", "preference"),
                           ("The customer wants running shoes for a marathon.", "goal"),
                           ("The customer collects vintage watches.", "goal")]:
        memory.store.add("ravi", text, category, memory.embedder.embed([text])[0], memory.embedder.model)
    recalled = [m.text for m in memory.recall("ravi", "Which running shoes do you have?")]
    assert "The customer prefers replies in Hindi." in recalled        # profile: always
    assert "The customer wants running shoes for a marathon." in recalled   # similar goal
    assert "The customer collects vintage watches." not in recalled     # not similar, not profile


def test_remember_removes_pii_before_the_llm_sees_it(tmp_path):
    llm = OneReply('{"facts": [{"text": "The customer prefers email updates.", "category": "preference"}]}')
    report = make_memory(tmp_path, llm).remember("ravi", "Send updates to ravi@example.com please", "Sure.")
    assert report.added == ["The customer prefers email updates."] and report.pii_removed == ["email"]
    assert "ravi@example.com" not in llm.messages[0]


def test_a_failing_embedder_means_no_memory_not_an_error(tmp_path):
    class Broken:
        model = "broken"

        def embed(self, texts):
            raise ConnectionError("ollama down")
    memory = LongTermMemory(MemoryStore(tmp_path / "m.db"), Broken(), MemoryExtractor(None))
    assert memory.recall("ravi", "hello") == []


def test_a_failing_extractor_means_nothing_is_saved(tmp_path):
    memory = make_memory(tmp_path, OneReply(error=TimeoutError()))
    report = memory.remember("ravi", "Please reply in Hindi.", "OK.")
    assert report.rejected == ["llm_error"] and memory.memories("ravi") == []


def test_unit_vectors():
    matrix = HashingEmbedder().embed(["hello world", ""])
    assert np.isclose(np.linalg.norm(matrix[0]), 1.0) and not matrix[1].any()
