"""make_secret.py: writes the secrets docker compose needs, and prints API keys for two test customers and two staff members.

    python3 make_secret.py

    secrets/mcp_token.txt     random token shared by agent-api and mcp-server (a file, never an env var)
    customer API keys         printed ONCE; only their sha256 hashes go into .env (AGENT_CUSTOMER_KEYS)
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

pairs = []
for customer in ("C1042", "C2077"):
    key = "se-" + secrets.token_urlsafe(24)
    pairs.append(f"{customer}={hashlib.sha256(key.encode()).hexdigest()}")
    print(f"API key of customer {customer} (shown once, keep it):  {key}")
staff = []
for member in ("S01", "S02"):
    key = "st-" + secrets.token_urlsafe(24)
    staff.append(f"{member}={hashlib.sha256(key.encode()).hexdigest()}")
    print(f"API key of staff member {member} (shown once, keep it):  {key}")
print(f"\nPut these lines in .env:\nAGENT_CUSTOMER_KEYS={','.join(pairs)}\nAGENT_STAFF_KEYS={','.join(staff)}")
