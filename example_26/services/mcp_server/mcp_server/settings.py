"""
settings.py: every setting of the MCP server, read ONCE at start and checked.

Sources, strongest first: environment variables (MCP_...), then secret files in
SECRETS_DIR (default /run/secrets, where `docker compose` puts them), then the defaults.
A missing or short token stops the server at start with a clear message (fail fast), instead
of a server that runs and refuses every request later.
"""
import os
from datetime import date
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

SECRETS_DIR = os.environ.get("SECRETS_DIR", "/run/secrets")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MCP_", extra="ignore",
                                      secrets_dir=SECRETS_DIR if Path(SECRETS_DIR).is_dir() else None)

    host: str = "0.0.0.0"
    port: int = Field(8001, ge=1, le=65535)
    token: SecretStr = Field(description="shared with agent-api; file /run/secrets/mcp_token")
    allowed_hosts: str = "mcp-server:8001,localhost:8001,127.0.0.1:8001"
    log_level: str = "info"
    data_dir: str = "/data"                      # the refund ledger (a volume)
    today: date | None = None                    # fixed "today" for tests and demos; None = the real date

    @field_validator("token")
    @classmethod
    def long_enough(cls, value: SecretStr) -> SecretStr:
        text = value.get_secret_value().strip()
        if len(text) < 32:
            raise ValueError("MCP token must be at least 32 characters (python3 make_secret.py)")
        return SecretStr(text)

    def host_list(self) -> list[str]:
        return [h.strip() for h in self.allowed_hosts.split(",") if h.strip()]
