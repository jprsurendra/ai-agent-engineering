"""composekit.py: start the compose stack (fake model) for a test module, and small HTTP helpers."""
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def docker_ok() -> bool:
    return shutil.which("docker") is not None and subprocess.run(["docker", "info"], capture_output=True).returncode == 0


class Stack:
    def __init__(self, project: str, port: int, extra_env: dict | None = None):
        self.key = "se-" + secrets.token_urlsafe(16)                    # customer C1042
        self.other_key = "se-" + secrets.token_urlsafe(16)              # customer C2077
        self.url = f"http://127.0.0.1:{port}"
        keys = f"C1042={hashlib.sha256(self.key.encode()).hexdigest()},C2077={hashlib.sha256(self.other_key.encode()).hexdigest()}"
        self.staff_key = "st-" + secrets.token_urlsafe(16)              # staff S01
        self.env = {**os.environ, "AGENT_CUSTOMER_KEYS": keys, "AGENT_PORT": str(port),
                    "AGENT_STAFF_KEYS": f"S01={hashlib.sha256(self.staff_key.encode()).hexdigest()}",
                    **(extra_env or {})}
        self.compose = ["docker", "compose", "-p", project, "-f", "compose.yaml", "-f", "compose.test.yaml"]
        self.seconds = 0.0
        self.token = ""

    def run(self, *args, timeout: float = 180) -> subprocess.CompletedProcess:
        return subprocess.run([*self.compose, *args], cwd=ROOT, env=self.env, capture_output=True, text=True,
                              timeout=timeout)

    def container(self, service: str) -> dict:
        container_id = self.run("ps", "-a", "-q", service).stdout.strip()
        return json.loads(subprocess.run(["docker", "inspect", container_id], capture_output=True, text=True).stdout)[0]

    def control_model(self, **change) -> None:
        """The fake model's test-only /control endpoint, called from inside the compose network."""
        code = ("import json, urllib.request; urllib.request.urlopen(urllib.request.Request("
                f"'http://127.0.0.1:11434/control', data=json.dumps({change!r}).encode(), method='POST'), timeout=5)")
        done = self.run("exec", "-T", "ollama", "python", "-c", code)
        assert done.returncode == 0, done.stderr

    def ask(self, message: str, timeout: float = 30, key: str | None = None) -> tuple[int, dict]:
        """A new session and one message in it."""
        status, body = http("POST", self.url + "/v1/sessions", None, key or self.key, timeout)
        if status != 201:
            return status, body
        return http("POST", f"{self.url}/v1/sessions/{body['session_id']}/messages", {"message": message},
                    key or self.key, timeout)

    def ready(self) -> tuple[int, dict]:
        return http("GET", self.url + "/health/ready", timeout=5)


def http(method: str, url: str, body: dict | None = None, key: str | None = None,
         timeout: float = 30) -> tuple[int, dict]:
    """(status, json). Status 0 = no HTTP answer at all (refused, reset, timeout)."""
    request = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body else None,
                                     headers={"Content-Type": "application/json", **({"X-API-Key": key} if key else {})})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read() or b"{}")
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
        return 0, {}


def wait_until(check, timeout: float = 60, every: float = 0.2) -> float:
    """Seconds until check() is true; raises after timeout."""
    start = time.perf_counter()
    while time.perf_counter() - start < timeout:
        if check():
            return time.perf_counter() - start
        time.sleep(every)
    raise TimeoutError(f"not true after {timeout} s")


@contextmanager
def running_stack(project: str, port: int, **extra_env):
    if not (ROOT / "secrets" / "mcp_token.txt").exists():
        subprocess.run(["python3", "make_secret.py"], cwd=ROOT, check=True, capture_output=True)
    stack = Stack(project, port, extra_env)
    stack.token = (ROOT / "secrets" / "mcp_token.txt").read_text().strip()
    start = time.perf_counter()
    up = stack.run("up", "-d", "--build", "--wait", timeout=600)
    stack.seconds = time.perf_counter() - start
    try:
        assert up.returncode == 0, up.stderr[-2000:]
        yield stack
    finally:
        stack.run("down", "-v", "--remove-orphans", timeout=180)
