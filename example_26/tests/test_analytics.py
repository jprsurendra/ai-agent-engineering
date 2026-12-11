"""Example 26 part 3: staff questions about the data, through agent-api to the analytics service."""
import pytest

from tests.conftest import API_KEY, STAFF_KEY, ThreadServer, free_port

STAFF = {"X-API-Key": STAFF_KEY}


def control(**change):
    import server as fake
    fake.STATE.update(change)


@pytest.fixture
def analytics(fake_llm, monkeypatch):
    from analytics_api.app import create_app
    from analytics_api.settings import Settings
    port = free_port()
    running = ThreadServer(create_app(Settings(model_base_url=fake_llm, sandbox="limits", code_timeout_seconds=5)),
                           port).start()
    monkeypatch.setenv("AGENT_ANALYTICS_URL", f"http://127.0.0.1:{port}")
    yield running
    running.stop()


@pytest.fixture
def staff_client(analytics, agent_env):
    from fastapi.testclient import TestClient

    from agent_api.app import create_app
    from agent_api.settings import Settings
    with TestClient(create_app(Settings())) as test_client:
        yield test_client


def ask(client, question: str, headers=STAFF):
    return client.post("/v1/staff/analytics", json={"question": question}, headers=headers)


def test_a_staff_question_is_answered_from_code_that_ran_in_the_sandbox(staff_client):
    body = ask(staff_client, "Which category had the highest revenue?").json()
    assert body["status"] == "answered" and "Electronics" in body["answer"] and body["sandbox"] == "limits"
    assert body["code"].startswith("result = df[df.status == 'delivered']")
    assert body["result"] == {"kind": "value", "value": "Electronics"}


def test_every_question_is_audited(staff_client):
    ask(staff_client, "Which city brought the most revenue?")
    import os
    import sqlite3
    from pathlib import Path
    db = sqlite3.connect(Path(os.environ["AGENT_DATA_DIR"]) / "agent.db")
    try:
        rows = db.execute("SELECT actor, action, detail FROM audit").fetchall()
    finally:
        db.close()
    assert rows == [("S01", "analytics_question", "Which city brought the most revenue?")]


def test_customers_cannot_ask(staff_client):
    assert ask(staff_client, "Which category had the highest revenue?", {"X-API-Key": API_KEY}).status_code == 401


def test_a_business_rule_mistake_is_refused_not_answered(staff_client):
    body = ask(staff_client, "What is the average order value?").json()     # the fake writes the naive AOV
    assert body["status"] == "failed" and "aov_not_delivered_only" in body["answer"]
    assert all("refused by the checks" in step for step in body["trail"])


def test_the_static_check_still_says_no_to_honest_mistakes(staff_client):
    control(analyst_code="import os\nresult = os.getcwd()")
    body = ask(staff_client, "Where am I?").json()
    assert body["status"] == "failed" and "refused by the static check" in body["trail"][0]


def test_analytics_down_is_503(staff_client, analytics):
    analytics.stop()
    assert ask(staff_client, "Which category had the highest revenue?").json() == {
        "detail": "the analytics service is not available"}


def test_not_configured_is_503(client):
    assert ask(client, "Which category had the highest revenue?").json() == {
        "detail": "the analytics service is not configured"}


def test_the_service_refuses_an_unavailable_sandbox_level(fake_llm):
    from fastapi.testclient import TestClient

    from analytics_api.app import create_app
    from analytics_api.settings import Settings
    from agent.runner import SandboxUnavailable, unavailable_reason
    if unavailable_reason("namespaces") is None:
        pytest.skip("namespaces work here; the refusal is shown where they do not (inside the container)")
    with pytest.raises(SandboxUnavailable), TestClient(create_app(Settings(model_base_url=fake_llm, sandbox="namespaces"))):
        pass
