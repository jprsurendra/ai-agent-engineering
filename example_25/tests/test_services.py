"""Example 25 part 1: both services in-process: settings, auth, health, the request end to end."""
import pytest
from pydantic import ValidationError

from tests.conftest import API_KEY


def ask(client, message: str, key: str = API_KEY):
    return client.post("/v1/ask", json={"message": message}, headers={"X-API-Key": key})


# ---- end to end ---------------------------------------------------------------------------
def test_order_question_end_to_end(client):
    response = ask(client, "Where is my order ORD-100003?")
    assert response.status_code == 200, response.text
    body = response.json()
    assert "laptop backpack" in body["answer"] and "status shipped" in body["answer"]
    assert body["steps"] == [{"tool": "get_order_status", "ok": True}] and len(body["request_id"]) == 16


def test_policy_question_uses_the_other_tool(client):
    body = ask(client, "Do you deliver on Sundays?").json()
    assert body["steps"][0]["tool"] == "search_policies" and "metro cities only" in body["answer"]


def test_a_tool_error_reaches_the_model_as_text(client):
    body = ask(client, "Where is ORD-999999?").json()
    assert "ORD-999999: not found" in body["answer"]


# ---- the caller's side --------------------------------------------------------------------
@pytest.mark.parametrize("key", ["", "wrong-key"])
def test_unknown_api_key_is_401(client, key):
    assert ask(client, "Where is ORD-100003?", key).status_code == 401


@pytest.mark.parametrize("body", [{}, {"message": ""}, {"message": "x" * 2001}, {"msg": "hi"}])
def test_bad_body_is_422(client, body):
    assert client.post("/v1/ask", json=body, headers={"X-API-Key": API_KEY}).status_code == 422


# ---- health -------------------------------------------------------------------------------
def test_live_and_ready(client):
    assert client.get("/health/live").json() == {"status": "ok", "service": "agent-api"}
    assert client.get("/health/ready").json() == {"status": "ok", "model": "ok", "mcp": "ok"}


def test_not_ready_when_our_model_is_missing(client, monkeypatch):
    import server as fake
    monkeypatch.setattr(fake, "MODEL", "some-other-model")          # Ollama without `ollama pull`
    response = client.get("/health/ready")
    assert response.status_code == 503 and response.json()["model"] == "model_missing"


def test_mcp_server_down(client, agent_env):
    agent_env.stop()
    ready = client.get("/health/ready")
    assert ready.status_code == 503 and ready.json()["mcp"] == "down"
    response = ask(client, "Where is ORD-100003?")
    assert response.status_code == 503 and "MCP server" in response.json()["detail"]


def test_model_server_down(client, monkeypatch):
    client.app.state.agent.model = __import__("openai").AsyncOpenAI(
        base_url="http://127.0.0.1:9/v1", api_key="x", max_retries=0, timeout=2)
    response = ask(client, "Where is ORD-100003?")
    assert response.status_code == 503 and response.json()["detail"] == "the model server is not available"


# ---- the MCP server's own door ------------------------------------------------------------
def test_mcp_server_refuses_without_token(mcp_server):
    import httpx2
    url = f"http://127.0.0.1:{mcp_server.port}"
    assert httpx2.post(f"{url}/mcp", json={}).status_code == 401
    assert httpx2.post(f"{url}/mcp", json={}, headers={"Authorization": "Bearer nope"}).status_code == 401
    assert httpx2.get(f"{url}/health/ready").status_code == 200


def test_mcp_server_refuses_a_foreign_host_header(mcp_server, mcp_token):
    """DNS-rebinding protection: only the host names in MCP_ALLOWED_HOSTS."""
    import httpx2
    response = httpx2.post(f"http://127.0.0.1:{mcp_server.port}/mcp", json={},
                           headers={"Authorization": f"Bearer {mcp_token}", "Host": "evil.example:80",
                                    "Content-Type": "application/json", "Accept": "application/json, text/event-stream"})
    assert response.status_code == 421


# ---- settings: fail fast ------------------------------------------------------------------
def test_agent_settings_refuse_bad_values(monkeypatch):
    from agent_api.settings import Settings
    monkeypatch.setenv("AGENT_MCP_TOKEN", "short")
    monkeypatch.setenv("AGENT_API_KEY_SHA256", "not-a-hash")
    monkeypatch.setenv("AGENT_MODEL_BASE_URL", "ollama:11434")
    with pytest.raises(ValidationError) as error:
        Settings()
    fields = {e["loc"][0] for e in error.value.errors()}
    assert fields == {"mcp_token", "api_key_sha256", "model_base_url"}


def test_secret_comes_from_a_file(tmp_path, monkeypatch, mcp_token):
    """Docker secrets: a file per secret, named like the setting, in SECRETS_DIR."""
    from pydantic_settings import SettingsConfigDict

    from mcp_server.settings import Settings
    (tmp_path / "mcp_token").write_text(mcp_token + "\n")
    monkeypatch.delenv("MCP_TOKEN", raising=False)

    class FromFiles(Settings):
        model_config = SettingsConfigDict(env_prefix="MCP_", extra="ignore", secrets_dir=str(tmp_path))
    assert FromFiles().token.get_secret_value() == mcp_token
    assert mcp_token not in repr(FromFiles())                       # SecretStr hides it in logs and reprs


def test_main_exits_2_on_bad_settings(monkeypatch, capsys):
    from agent_api.__main__ import main
    monkeypatch.delenv("AGENT_MCP_TOKEN", raising=False)
    monkeypatch.setenv("AGENT_API_KEY_SHA256", "x")
    assert main() == 2
    assert "agent-api: invalid settings" in capsys.readouterr().err
