"""
settings.py: every setting of agent-api, read ONCE at start and checked (fail fast).

Environment variables AGENT_..., then secret files in SECRETS_DIR (/run/secrets), then defaults.

    AGENT_MODEL_BASE_URL   http://ollama:11434/v1   (compose service name, not localhost)
    AGENT_MODEL_NAME       qwen2.5:3b
    AGENT_MCP_URL          http://mcp-server:8001/mcp
    agent_mcp_token        a SECRET FILE (compose secret), the same token mcp-server holds
    AGENT_API_KEY_SHA256   comma-separated sha256 hashes of the keys callers send in X-API-Key;
                           the keys themselves are never stored by the service
"""
import os
import re
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

SECRETS_DIR = os.environ.get("SECRETS_DIR", "/run/secrets")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGENT_", extra="ignore",
                                      secrets_dir=SECRETS_DIR if Path(SECRETS_DIR).is_dir() else None)

    host: str = "0.0.0.0"
    port: int = Field(8000, ge=1, le=65535)
    model_base_url: str = "http://ollama:11434/v1"
    model_name: str = "qwen2.5:3b"
    model_api_key: SecretStr = SecretStr("ollama")        # Ollama ignores it; a hosted model needs a real one
    model_timeout_seconds: float = Field(60.0, gt=0, le=600)
    mcp_url: str = "http://mcp-server:8001/mcp"
    mcp_token: SecretStr
    mcp_timeout_seconds: float = Field(15.0, gt=0, le=120)
    api_key_sha256: str
    max_steps: int = Field(4, ge=1, le=10)
    model_provider: str = "ollama"                       # gen_ai.provider.name on the spans
    trace_content: bool = False                          # put a REDACTED prompt preview on chat spans
    log_level: str = "info"

    @field_validator("mcp_token")
    @classmethod
    def long_enough(cls, value: SecretStr) -> SecretStr:
        text = value.get_secret_value().strip()
        if len(text) < 32:
            raise ValueError("MCP token must be at least 32 characters (python3 make_secret.py)")
        return SecretStr(text)

    @field_validator("api_key_sha256")
    @classmethod
    def hashes(cls, value: str) -> str:
        found = [h.strip().lower() for h in value.split(",") if h.strip()]
        if not found or not all(SHA256.match(h) for h in found):
            raise ValueError("AGENT_API_KEY_SHA256 must hold sha256 hex hashes "
                             "(printf %s \"$KEY\" | sha256sum)")
        return ",".join(found)

    @field_validator("model_base_url", "mcp_url")
    @classmethod
    def http_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://")
        return value.rstrip("/")

    def key_hashes(self) -> set[str]:
        return set(self.api_key_sha256.split(","))
