"""make_secret.py: writes the secrets docker compose needs, and prints an API key for you.

    python3 make_secret.py

    secrets/mcp_token.txt      random token shared by agent-api and mcp-server (a file, never an env var)
    the API key                printed ONCE; only its sha256 goes into .env (AGENT_API_KEY_SHA256)
"""
import hashlib
import secrets
from pathlib import Path

HERE = Path(__file__).resolve().parent

token_file = HERE / "secrets" / "mcp_token.txt"
token_file.parent.mkdir(exist_ok=True)
if token_file.exists():
    print(f"{token_file} exists: kept")
else:
    token_file.write_text(secrets.token_hex(32) + "\n")
    token_file.chmod(0o644)                      # the services run as user 10001 and must read it
    print(f"wrote {token_file}")

key = "se-" + secrets.token_urlsafe(24)
print(f"\nYour API key (shown once, keep it):   {key}")
print(f"Put this line in .env:                AGENT_API_KEY_SHA256={hashlib.sha256(key.encode()).hexdigest()}")
