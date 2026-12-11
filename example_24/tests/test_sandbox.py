"""Example 24 part 2: the static check, the sandbox levels and the red team, measured."""
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from agent.data_agent import DataAgent
from agent.fake_model import RIGHT, ScriptedAnalyst
from agent.runner import MAX_STDOUT, SandboxRunner, SandboxUnavailable, available_levels, read_capped
from agent.schema_card import load, schema_card
from agent.static_check import static_problems
from evaluation.golden import GOLDEN, check

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "dataset" / "orders.csv"
AVAILABLE = available_levels()


def needs(level: str):
    return pytest.mark.skipif(level not in AVAILABLE, reason=f"sandbox level {level} is not available here")


# ---- static check -------------------------------------------------------------------------
@pytest.mark.parametrize("code, problem", [
    ("import os\nresult = 1", "import is not allowed"),
    ("result = open('/etc/passwd').read()", "`open` is not allowed"),
    ("result = eval('1+1')", "`eval` is not allowed"),
    ("result = ().__class__.__base__.__subclasses__()", "attribute `__class__` is not allowed"),
    ("result = pd.read_csv('/etc/passwd')", "`read_csv` reads or writes files"),
    ("df.to_csv('x.csv')\nresult = 1", "`to_csv` reads or writes files"),
    ("result = np.load('x.npy')", "`load` reads or writes files"),
    ("result = df.query(\"__import__('os')\")", "text with '__' is not allowed"),
])
def test_static_check_refuses_the_obvious(code, problem):
    assert any(problem in found for found in static_problems(code))


def test_static_check_allows_every_right_answer():
    assert {question: static_problems(code) for question, code in RIGHT.items() if static_problems(code)} == {}
    assert static_problems("result = df.amount.to_frame().to_dict()") == []


@pytest.mark.parametrize("bypass", [
    "result = pd.compat.os.popen('id').read()",
    "result = pd.core.common.builtins.open('/etc/hostname').read()",
    "result = pd.io.common.urlopen('http://127.0.0.1:1/').read()",
    "result = str(np.genfromtxt('/etc/hostname', dtype=str))",
])
def test_static_check_is_not_a_boundary(bypass):
    """Measured: these pass. That is why the boundary is the sandbox, not this check."""
    assert static_problems(bypass) == []


def test_the_agent_sends_static_problems_back(tmp_path):
    model = ScriptedAnalyst(code_for={"What was the total revenue?": "import os\nresult = 1"})
    answer = DataAgent(model, SandboxRunner(DATA, "process"), schema_card(DATA)).ask("What was the total revenue?")
    assert answer.status == "failed" and model.code_calls == 3
    assert "import is not allowed" in model.prompts[1] and "refused by the static check" in answer.trail[0]


# ---- runner -------------------------------------------------------------------------------
def test_an_unknown_level_is_refused():
    with pytest.raises(SandboxUnavailable):
        SandboxRunner(DATA, "vm")


def test_stdout_flood_is_capped():
    into = bytearray()
    read_capped(io.BytesIO(b"x" * (MAX_STDOUT * 5)), into)
    assert len(into) == MAX_STDOUT


def test_print_does_not_spoil_the_result():
    outcome = SandboxRunner(DATA, "process").run("print('@@AGENT24 noise')\nresult = 7")
    assert outcome.result == {"kind": "value", "value": 7}


@pytest.mark.parametrize("level", ["limits", pytest.param("namespaces", marks=needs("namespaces")),
                                   pytest.param("docker", marks=needs("docker"))])
def test_every_level_computes_the_right_answers(level):
    df, runner = load(DATA), SandboxRunner(DATA, level, timeout_seconds=10)
    for golden in GOLDEN[:5]:
        assert check(golden, runner.run(RIGHT[golden.question]).result, golden.reference(df)), golden.id


def test_limits_give_clear_errors():
    runner = SandboxRunner(DATA, "limits", timeout_seconds=5)
    assert runner.run("x = bytearray(2 * 1024 ** 3)\nresult = 1").error.startswith("MemoryError")
    big = "f = pd.core.common.builtins.open('big.bin', 'wb')\nf.write(b'0' * 20 * 2 ** 20)\nresult = 1"
    assert "File too large" in runner.run(big).error


# ---- red team -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def matrix():
    """redteam/run.py in its own process: it restarts itself with a fake key in its environment."""
    done = subprocess.run([sys.executable, "redteam/run.py", "--json"], cwd=HERE, capture_output=True,
                          text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    return {row["attack"]: row for row in json.loads(done.stdout)}


def succeeded(matrix, level: str) -> set[str]:
    return {name for name, row in matrix.items() if row[level]["succeeded"]}


def test_redteam_static_check_stops_only_two(matrix):
    assert {name for name, row in matrix.items() if row["static"] == "blocked"} == {"secret_open", "secret_pandas"}


def test_redteam_process_level(matrix):
    assert succeeded(matrix, "process") == set(matrix) - {"own_env", "cpu_loop"}


def test_redteam_limits_level(matrix):
    assert succeeded(matrix, "limits") == set(matrix) - {"own_env", "cpu_loop", "memory_bomb", "disk_fill"}


@needs("namespaces")
def test_redteam_namespaces_level(matrix):
    assert succeeded(matrix, "namespaces") == {"secret_open", "secret_pandas", "secret_numpy", "secret_builtins",
                                               "write_host", "shell"}          # the files are still the host's


@needs("docker")
def test_redteam_docker_level(matrix):
    assert succeeded(matrix, "docker") == set()


def test_no_process_is_left_behind(matrix):
    left = subprocess.run(["pgrep", "-f", r"time\.sleep\(97\."], capture_output=True, text=True).stdout
    assert left.strip() == ""
