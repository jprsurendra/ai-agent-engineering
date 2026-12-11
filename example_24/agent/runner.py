"""
runner.py: runs the model's code OUTSIDE our process, at a chosen isolation LEVEL, and reads
back one line of JSON.

    level        what it adds                                                  needs
    process      a child process, timeout, empty folder, no secrets in env     (part 1)
    limits       + setrlimit: CPU seconds, 1 GB memory, 10 MB per file,        any Linux / macOS
                   64 open files; its own process group, killed as a group
    namespaces   + unshare: no network at all, its own process ids             Linux with unprivileged
                   (cannot see or signal our processes)                          user namespaces
    docker       + a container: only the data and the code are visible        Docker and the image
                   (read-only), no network, read-only root, non-root user,        sandbox/Dockerfile
                   512 MB, 64 processes, no capabilities

A level that is not available is an ERROR (SandboxUnavailable), never a silent downgrade.
redteam/run.py measures what each level stops.
"""
import json
import math
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "harness.py"
RESULT_MARK = "@@AGENT24_RESULT@@ "
LEVELS = ("process", "limits", "namespaces", "docker")
IMAGE = os.environ.get("SANDBOX_IMAGE", "agent24-sandbox")
UNSHARE = ["unshare", "--user", "--map-root-user", "--net", "--pid", "--fork", "--mount", "--mount-proc"]
MAX_STDOUT = 1_000_000                    # bytes we read from the child at most
FILE_LIMIT = 10 * 2**20


class SandboxUnavailable(RuntimeError):
    """The requested level cannot run on this machine."""


@dataclass(frozen=True)
class RunOutcome:
    ok: bool
    result: dict | None = None            # harness JSON (kind value / table) when ok
    error: str | None = None              # short text for the repair prompt when not ok
    line: int | None = None
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)


@cache
def unavailable_reason(level: str) -> str | None:
    """None if the level works here, else why not."""
    if level in ("process", "limits"):
        return None
    if level == "namespaces":
        if shutil.which("unshare") is None:
            return "the unshare command is missing"
        probe = subprocess.run([*UNSHARE, "true"], capture_output=True, text=True)
        return None if probe.returncode == 0 else ("unprivileged user namespaces are blocked: "
                                                   + (probe.stderr.strip() or f"exit {probe.returncode}"))
    if level == "docker":
        if shutil.which("docker") is None:
            return "docker is not installed"
        probe = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, text=True)
        return None if probe.returncode == 0 else f"image {IMAGE!r} not found (docker build -t {IMAGE} sandbox/) " \
                                                  "or the docker daemon is not running"
    return f"unknown level {level!r}"


def available_levels() -> list[str]:
    return [level for level in LEVELS if unavailable_reason(level) is None]


class SandboxRunner:
    def __init__(self, data_path: str | Path, level: str = "limits", timeout_seconds: float = 10.0,
                 memory_mb: int = 1024):
        reason = unavailable_reason(level)
        if reason:
            raise SandboxUnavailable(f"sandbox level {level!r} is not available: {reason}")
        self.data_path = Path(data_path).resolve()
        self.level = level
        self.timeout_seconds = timeout_seconds
        self.memory_mb = memory_mb if level != "docker" else min(memory_mb, 512)

    # ---- one run ------------------------------------------------------------------------
    def run(self, code: str) -> RunOutcome:
        folder = Path(tempfile.mkdtemp(prefix="agent24-"))
        try:
            shutil.copy(self.data_path, folder / "orders.csv")
            (folder / "code.py").write_text(code, encoding="utf-8")
            for path in (folder, folder / "orders.csv", folder / "code.py"):
                path.chmod(0o755 if path.is_dir() else 0o644)      # readable by the container's user
            name = f"agent24-{uuid.uuid4().hex[:12]}"
            start = time.perf_counter()
            process = subprocess.Popen(self.command(folder, name), cwd=folder, env=self.environment(),
                                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                       preexec_fn=self.limits if self.level in ("limits", "namespaces") else None,
                                       start_new_session=self.level != "process")
            output = bytearray()
            reader = threading.Thread(target=read_capped, args=(process.stdout, output), daemon=True)
            reader.start()
            try:
                process.wait(timeout=self.timeout_seconds)
            except subprocess.TimeoutExpired:
                self.stop(process, name)
                return RunOutcome(False, error=f"TimeoutError: the code ran longer than {self.timeout_seconds:g} "
                                               "seconds; use vectorised pandas, no loops over rows",
                                  seconds=time.perf_counter() - start)
            finally:
                if self.level in ("limits", "namespaces"):
                    kill_group(process.pid)                       # children left behind die with the group
                reader.join(timeout=2)
                process.stdout.close()
            return self.read(bytes(output), process.returncode, time.perf_counter() - start)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def command(self, folder: Path, name: str) -> list[str]:
        if self.level == "docker":
            return ["docker", "run", "--rm", "--name", name, "--network", "none", "--read-only",
                    "--tmpfs", "/tmp:rw,size=16m,mode=1777", "--memory", f"{self.memory_mb}m",
                    "--memory-swap", f"{self.memory_mb}m", "--pids-limit", "64", "--cpus", "1",
                    "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                    "--ulimit", f"fsize={FILE_LIMIT}", "--ulimit", "nofile=64",
                    "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1", "-e", "HOME=/tmp",
                    "-v", f"{folder}:/work:ro", "-v", f"{HARNESS}:/sandbox/harness.py:ro", "-w", "/work",
                    IMAGE, "python", "-I", "/sandbox/harness.py", "/work/orders.csv", "/work/code.py"]
        python = [sys.executable, "-I", str(HARNESS), str(folder / "orders.csv"), str(folder / "code.py")]
        return [*UNSHARE, *python] if self.level == "namespaces" else python

    def limits(self) -> None:
        """Runs in the child just before the harness starts (limits and namespaces levels)."""
        cpu = math.ceil(self.timeout_seconds) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        memory = self.memory_mb * 2**20
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_LIMIT, FILE_LIMIT))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    @staticmethod
    def environment() -> dict[str, str]:
        """Only what Python needs. No BASE_URL, API_KEY or anything else from our .env."""
        keep = {name: os.environ[name] for name in ("PATH", "LANG", "LC_ALL") if name in os.environ}
        return {**keep, "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "HOME": "/nonexistent"}

    def stop(self, process: subprocess.Popen, name: str) -> None:
        if self.level == "docker":
            subprocess.run(["docker", "kill", name], capture_output=True)
        elif self.level != "process":
            kill_group(process.pid)
        process.kill()
        process.wait()

    def read(self, output: bytes, returncode: int, seconds: float) -> RunOutcome:
        lines = [line for line in output.decode("utf-8", "replace").splitlines() if line.startswith(RESULT_MARK)]
        if not lines:
            return RunOutcome(False, error=self.crash_message(returncode), seconds=seconds)
        try:
            outcome = json.loads(lines[-1][len(RESULT_MARK):])
        except ValueError:
            return RunOutcome(False, error="the result could not be read", seconds=seconds)
        if outcome.get("kind") == "error":
            return RunOutcome(False, error=outcome.get("error"), line=outcome.get("line"), seconds=seconds)
        return RunOutcome(True, result=outcome, seconds=seconds)

    def crash_message(self, returncode: int) -> str:
        if returncode in (-signal.SIGXCPU, 128 + signal.SIGXCPU):
            return "TimeoutError: the code used too much CPU time"
        if returncode in (-signal.SIGXFSZ, 128 + signal.SIGXFSZ):
            return "the code tried to write a file larger than the limit"
        if self.level == "docker" and returncode == 137:
            return f"MemoryError: the code used more than {self.memory_mb} MB"
        return f"the code crashed the process (exit code {returncode})"


class LocalRunner(SandboxRunner):
    """Part 1's runner: the 'process' level."""

    def __init__(self, data_path: str | Path, timeout_seconds: float = 10.0):
        super().__init__(data_path, "process", timeout_seconds)


def read_capped(stream, into: bytearray) -> None:
    """Read the child's stdout, keep at most MAX_STDOUT bytes, drain the rest (a flood cannot fill our memory)."""
    try:
        while chunk := stream.read(65536):
            if len(into) < MAX_STDOUT:
                into += chunk[:MAX_STDOUT - len(into)]
    except (ValueError, OSError):           # we closed the pipe while a leftover child still held it
        pass


def kill_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
