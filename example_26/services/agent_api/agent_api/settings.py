"""
settings.py: every setting of agent-api, read ONCE at start and checked (fail fast).

Environment variables AGENT_..., then secret files in SECRETS_DIR (/run/secrets), then defaults.

    AGENT_MODEL_BASE_URL   http://ollama:11434/v1   (compose service name, not localhost)
    AGENT_MODEL_NAME       qwen2.5:3b
    AGENT_MCP_URL          http://mcp-server:8001/mcp
    agent_mcp_token        a SECRET FILE (compose secret), the same token mcp-server holds
    AGENT_CUSTOMER_KEYS    C1042=<sha256>,C2077=<sha256>: which API key belongs to which customer;
                           the keys themselves are never stored by the service
    AGENT_DATA_DIR         /data: SQLite for sessions, turns and memories (a volume)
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
    customer_keys: str
    data_dir: str = "/data"
    history_turns: int = Field(6, ge=0, le=20)            # earlier turns the model sees
    canary: SecretStr = SecretStr("")                      # empty: a random one per start
    staff_keys: str = ""                                    # S01=<sha256>,S02=<sha256>; empty: no staff API
    refund_auto_limit: int = Field(1000, ge=0)             # above this, a person approves
    crash_at: str = ""                                      # TESTS ONLY: "after_payment" kills the process
    analytics_url: str = ""                                 # http://analytics:8002 (part 3); empty: off
    analytics_timeout_seconds: float = Field(180.0, gt=0)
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

    @field_validator("customer_keys")
    @classmethod
    def customer_hashes(cls, value: str) -> str:
        pairs = [p.strip() for p in value.split(",") if p.strip()]
        ok = pairs and all(re.match(r"^C\d{4}=[0-9a-fA-F]{64}$", p) for p in pairs)
        if not ok:
            raise ValueError("AGENT_CUSTOMER_KEYS must look like C1042=<sha256 hex>,C2077=<sha256 hex>")
        return ",".join(pairs)

    @field_validator("model_base_url", "mcp_url")
    @classmethod
    def http_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://")
        return value.rstrip("/")

    @field_validator("staff_keys")
    @classmethod
    def staff_hashes(cls, value: str) -> str:
        pairs = [p.strip() for p in value.split(",") if p.strip()]
        if not all(re.match(r"^S\d{2,4}=[0-9a-fA-F]{64}$", p) for p in pairs):
            raise ValueError("AGENT_STAFF_KEYS must look like S01=<sha256 hex>,S02=<sha256 hex>")
        return ",".join(pairs)

    def staff_by_hash(self) -> dict[str, str]:
        return {h.lower(): s for s, h in (p.split("=", 1) for p in self.staff_keys.split(",") if p)}

    def customers_by_hash(self) -> dict[str, str]:
        """{sha256(key): customer_id}"""
        return {h.lower(): c for c, h in (p.split("=", 1) for p in self.customer_keys.split(","))}
