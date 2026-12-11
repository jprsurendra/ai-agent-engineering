"""
settings.py: the analytics service's settings. Note what is NOT here: no token, no key, no
database password. The service holds nothing worth stealing; code that escapes the sandbox
into this container finds an order CSV it was allowed to read anyway.

    ANALYTICS_MODEL_BASE_URL   http://ollama:11434/v1
    ANALYTICS_SANDBOX          limits (default) | namespaces | process
                               "docker" is not offered: that would need the Docker socket in
                               this container, which is root on the host.
"""
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ANALYTICS_", extra="ignore")

    host: str = "0.0.0.0"
    port: int = Field(8002, ge=1, le=65535)
    model_base_url: str = "http://ollama:11434/v1"
    model_name: str = "qwen2.5:3b"
    model_timeout_seconds: float = Field(120.0, gt=0)
    sandbox: str = Field("limits", pattern=r"^(process|limits|namespaces)$")
    code_timeout_seconds: float = Field(10.0, gt=0, le=60)
    log_level: str = "info"
