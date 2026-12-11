This folder holds secret files for `docker compose` (git-ignored, except this note).

    python3 make_secret.py        # writes secrets/mcp_token.txt (a random 32-byte token)

Compose mounts it into both services as a file under /run/secrets/, never as an
environment variable and never inside an image.
