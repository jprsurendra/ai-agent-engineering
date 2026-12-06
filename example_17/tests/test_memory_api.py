"""
Tests for long-term memory through the web API (example 17). No Ollama: MemoryFake + HashingEmbedder.

    python3 -m pytest -q tests/test_memory_api.py

The scenario: Ravi tells the assistant once that he wants replies in Hindi and lives in Pune.
Days later (a NEW app on the same memory.db = a server restart) the assistant still knows it.
Priya, on the same server, never sees anything about Ravi.
"""
import pytest
from fastapi.testclient import TestClient

from api import Settings, create_app
from memory import HashingEmbedder
from tests.memory_fakes import MemoryFake, resilient

RAVI = {"X-User-Id": "ravi"}
PRIYA = {"X-User-Id": "priya"}


@pytest.fixture
def make_client(tmp_path):
    clients = []

    def factory(model=None, db="memory.db", embedder=None, **settings):
        settings.setdefault("memory_db", str(tmp_path / db))
        app = create_app(Settings(**settings), llm_client=resilient(model or MemoryFake()),
                         embedder=embedder or HashingEmbedder())
        clients.append(TestClient(app).__enter__())
        return clients[-1]
    yield factory
    for client in clients:
        client.__exit__(None, None, None)


def chat(client, message, headers=RAVI, session_id=None):
    body = {"message": message} | ({"session_id": session_id} if session_id else {})
    return client.post("/chat", json=body, headers=headers)


def texts(client, headers=RAVI):
    return [m["text"] for m in client.get("/me/memories", headers=headers).json()["memories"]]


def test_a_preference_is_remembered_across_a_restart(make_client):
    first = make_client()
    reply = chat(first, "Please reply in Hindi from now on. Where is ORD-100001?").json()
    assert reply["ok"] and not reply["reply"].startswith("[hi]")     # learnt AFTER this reply
    assert texts(first) == ["The customer prefers replies in Hindi."]

    restarted = make_client()                                         # same memory.db, new process
    reply = chat(restarted, "Where is ORD-100002?").json()
    assert reply["reply"].startswith("[hi] ") and reply["memories_used"] == 1


def test_one_customer_never_sees_another_customers_memory(make_client):
    model = MemoryFake()
    client = make_client(model)
    chat(client, "Please reply in Hindi. I live in Pune.")
    reply = chat(client, "Where is ORD-100001?", headers=PRIYA).json()
    assert reply["memories_used"] == 0 and not reply["reply"].startswith("[hi]")
    assert "Pune" not in model.agent_prompts[-1] and texts(client, PRIYA) == []


def test_a_session_can_not_be_used_by_another_customer(make_client):
    client = make_client()
    session_id = chat(client, "Where is ORD-100001?").json()["session_id"]
    assert chat(client, "And now?", headers=PRIYA, session_id=session_id).status_code == 403
    assert chat(client, "And now?", headers={}, session_id=session_id).status_code == 403   # anonymous
    assert client.get(f"/sessions/{session_id}", headers=PRIYA).status_code == 403


def test_a_new_fact_replaces_the_old_one(make_client):
    client = make_client()
    chat(client, "I live in Pune.")
    chat(client, "I moved to Delhi last month.")
    assert texts(client) == ["The customer lives in Delhi."]


def test_customer_can_ask_in_chat_to_forget_a_fact(make_client):
    client = make_client()
    chat(client, "I live in Pune. Please reply in Hindi.")
    chat(client, "Please forget that I live in Pune.")
    assert texts(client) == ["The customer prefers replies in Hindi."]


def test_pii_never_reaches_the_extractor_or_the_memory(make_client):
    model = MemoryFake()
    client = make_client(model)
    chat(client, "My email is ravi@example.com and card 4111 1111 1111 1111")
    assert all("ravi@example.com" not in m and "4111" not in m for m in model.extractor_messages)
    assert texts(client) == []          # the careless fact contained "[email]" -> rejected by the checks


def test_questions_are_not_stored_as_memories(make_client):
    client = make_client()
    chat(client, "Where is my order ORD-100001?")
    assert texts(client) == []


def test_forget_one_memory_and_forget_me(make_client):
    client = make_client()
    session_id = chat(client, "I live in Pune. Please reply in Hindi.").json()["session_id"]
    memories = client.get("/me/memories", headers=RAVI).json()["memories"]
    city = next(m["id"] for m in memories if "Pune" in m["text"])

    assert client.delete(f"/me/memories/{city}", headers=PRIYA).status_code == 404   # not Priya's
    assert client.delete(f"/me/memories/{city}", headers=RAVI).status_code == 204
    assert texts(client) == ["The customer prefers replies in Hindi."]

    report = client.delete("/me", headers=RAVI).json()
    assert report == {"memories_deleted": 1, "sessions_closed": 1}
    assert texts(client) == [] and client.get(f"/sessions/{session_id}", headers=RAVI).status_code == 404


def test_anonymous_chat_works_but_nothing_is_remembered(make_client):
    model = MemoryFake()
    client = make_client(model)
    assert chat(client, "Please reply in Hindi.", headers={}).json()["ok"]
    assert model.extractor_messages == []
    assert client.get("/me/memories").status_code == 401


def test_a_malformed_user_id_is_rejected(make_client):
    client = make_client()
    assert chat(client, "hi", headers={"X-User-Id": "x"}).status_code == 422
    assert chat(client, "hi", headers={"X-User-Id": "ravi; DROP TABLE"}).status_code == 422


def test_old_turns_are_summarised_not_lost(make_client):
    model = MemoryFake()
    client = make_client(model, max_turns_kept=1)
    session_id = chat(client, "Where is ORD-100004?").json()["session_id"]
    chat(client, "Thanks. Do you sell headphones?", session_id=session_id)
    view = client.get(f"/sessions/{session_id}", headers=RAVI).json()
    assert len(view["turns"]) == 2 and view["summary"] == "The customer asked about ORD-100004."
    chat(client, "OK, anything else?", session_id=session_id)
    assert "Summary of the earlier part of THIS conversation" in model.agent_prompts[-1]
    assert "ORD-100004" in model.agent_prompts[-1]


def test_memory_failures_never_break_the_reply(make_client):
    client = make_client(MemoryFake(fail_extractor=True))
    reply = chat(client, "Please reply in Hindi. Where is ORD-100001?").json()
    assert reply["ok"] and "ORD-100001" in reply["reply"] and texts(client) == []


def test_memory_can_be_switched_off(make_client):
    client = make_client(memory_db="")
    assert chat(client, "Please reply in Hindi.").json()["ok"]
    assert client.get("/me/memories", headers=RAVI).status_code == 503


def test_stream_saves_memory_after_the_answer(make_client):
    client = make_client()
    with client.stream("POST", "/chat/stream", json={"message": "Please reply in Hindi."}, headers=RAVI) as response:
        events = [line.split(": ", 1)[1] for line in response.iter_lines() if line.startswith("event: ")]
    assert events[-2:] == ["answer", "done"]
    assert texts(client) == ["The customer prefers replies in Hindi."]
