"""python -m mcp_server: read the settings (or stop with the reason), then serve."""
import sys

import uvicorn
from pydantic import ValidationError

from .app import create_app
from .logs import setup
from .telemetry import setup_telemetry, shutdown_telemetry
from .settings import Settings


def main() -> int:
    try:
        settings = Settings()
    except ValidationError as error:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'settings'}: {e['msg']}" for e in error.errors())
        print(f"mcp-server: invalid settings: {problems}", file=sys.stderr)
        return 2
    setup("mcp-server", settings.log_level)
    setup_telemetry("mcp-server")                     # no-op unless OTEL_EXPORTER_OTLP_ENDPOINT is set
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level=settings.log_level,
                proxy_headers=False, server_header=False, log_config=None,
                timeout_graceful_shutdown=20)
    shutdown_telemetry()                          # flush buffered spans and metrics
    return 0


if __name__ == "__main__":
    sys.exit(main())
