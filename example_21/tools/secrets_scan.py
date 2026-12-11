"""
secrets_scan.py: look for secrets in the project files BEFORE they are committed or zipped.

    cd example_18
    python3 -m tools.secrets_scan            # exit 0: clean, exit 1: findings
    python3 -m tools.secrets_scan some/dir

It prints  file:line  kind  and NEVER the value: the scan output itself may end up in a CI
log, and a log is the last place a secret should be copied to.

What it looks for:
    private_key        -----BEGIN ... PRIVATE KEY-----
    aws_access_key     AKIA + 16 characters
    github_token       ghp_ / gho_ / ghs_ + 36 characters
    openai_style_key   sk-... with 20+ characters
    slack_token        xoxb- / xoxp- ...
    assigned_secret    API_KEY = "long-random-looking-value" (and token / secret / password)

What it checks about the project:
    gitignore_missing_env   .gitignore does not list .env

Skipped: .env itself (it is SUPPOSED to hold secrets and is git-ignored, checked above),
.env_sample (names and local defaults only), virtual envs, caches, and any line marked
'# secret-scan: ignore' (test fixtures that contain fake keys on purpose).
"""
import re
import sys
from pathlib import Path

PATTERNS = [
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36}\b")),
    ("openai_style_key", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[abpr]-[A-Za-z0-9-]{10,}\b")),
    ("assigned_secret", re.compile(
        r"(?i)\b[A-Z0-9_]*(?:api_key|secret|token|password)[A-Z0-9_]*\s*[:=]\s*['\"]?"
        r"(?=[A-Za-z0-9_\-/+]{20,})(?=[^'\"\s]*\d)(?=[^'\"\s]*[A-Za-z])[A-Za-z0-9_\-/+]{20,}")),
]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules"}
SKIP_FILES = {".env", ".env_sample"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".jsonl", ".toml", ".cfg", ".ini", ".yaml", ".yml",
                 ".sh", ".html", ".js", ""}
PRAGMA = "secret-scan: ignore"


def scan_text(text: str) -> list[tuple[int, str]]:
    """[(line number, kind)] for one file's text."""
    findings = []
    for number, line in enumerate(text.splitlines(), start=1):
        if PRAGMA in line:
            continue
        for kind, pattern in PATTERNS:
            if pattern.search(line):
                findings.append((number, kind))
                break
    return findings


def scan(root: Path) -> list[str]:
    root = root.resolve()
    findings: list[str] = []
    gitignore = root / ".gitignore"
    lines = gitignore.read_text(encoding="utf-8").splitlines() if gitignore.exists() else []
    if ".env" not in (line.strip() for line in lines):
        findings.append(".gitignore: gitignore_missing_env")

    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in SKIP_DIRS for part in relative.parts) or path.is_symlink() or not path.is_file():
            continue
        if path.name in SKIP_FILES or path.suffix not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        findings += [f"{relative}:{line}: {kind}" for line, kind in scan_text(text)]
    return findings


def main(argv: list[str]) -> int:
    root = Path(argv[0]) if argv else Path(__file__).resolve().parent.parent
    findings = scan(root)
    for finding in findings:
        print(finding)
    print(f"{len(findings)} finding(s) in {root.name}")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
