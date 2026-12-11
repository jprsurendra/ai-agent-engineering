"""
report.py: turn many CaseRuns into numbers you can act on, and compare with a baseline.

    pass rate          overall, per category, per check  -> WHERE does the agent fail?
    case status        pass / fail / flaky (with --repeat)
    cost               LLM calls, tool calls, tokens      -> is a change making it slower or pricier?
    latency            p50 and p95                        -> p95 = what the slowest 5% of users wait
    regressions        cases that passed in the baseline and fail now

The regression comparison is what makes an eval useful day to day: change a
prompt, a model or a tool description, run the eval, and see exactly what broke.
"""
import json
import math
from datetime import datetime
from pathlib import Path

from .runner import CaseRun


def percentile(values: list[float], percent: float) -> float:
    """Nearest-rank percentile: percentile([...], 95) = the value 95% of runs stay under."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percent / 100 * len(ordered)) - 1)]


def _rate(passed: int, total: int) -> float:
    return round(100 * passed / total, 1) if total else 0.0


def summarize(runs: list[CaseRun], model: str, repeat: int) -> dict:
    cases: dict[str, dict] = {}
    for run in runs:
        entry = cases.setdefault(run.case_id, {"category": run.category, "runs": 0, "passed": 0})
        entry["runs"] += 1
        entry["passed"] += run.passed
    for entry in cases.values():
        entry["status"] = ("pass" if entry["passed"] == entry["runs"] else
                           "fail" if entry["passed"] == 0 else "flaky")

    by_category: dict[str, list[int]] = {}
    for run in runs:
        by_category.setdefault(run.category, [0, 0])
        by_category[run.category][0] += run.passed
        by_category[run.category][1] += 1

    by_check: dict[str, list[int]] = {}
    for run in runs:
        for check in run.checks:
            by_check.setdefault(check.name, [0, 0])
            by_check[check.name][0] += check.passed
            by_check[check.name][1] += 1

    durations = [run.duration_ms for run in runs]
    total = len(runs) or 1
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "repeat": repeat,
        "total_runs": len(runs),
        "passed_runs": sum(run.passed for run in runs),
        "pass_rate": _rate(sum(run.passed for run in runs), len(runs)),
        "cases": cases,
        "by_category": {name: _rate(*counts) for name, counts in sorted(by_category.items())},
        "by_check": {name: _rate(*counts) for name, counts in sorted(by_check.items())},
        "latency_ms": {"p50": percentile(durations, 50), "p95": percentile(durations, 95)},
        "average_per_run": {
            "llm_calls": round(sum(run.llm_calls for run in runs) / total, 2),
            "tool_calls": round(sum(len(run.tool_calls) for run in runs) / total, 2),
            "prompt_tokens": round(sum(run.prompt_tokens for run in runs) / total),
            "completion_tokens": round(sum(run.completion_tokens for run in runs) / total),
        },
        "failures": [
            {"case": run.case_id, "run": run.run_index, "trace_id": run.trace_id,
             "failed_checks": [f"{check.name}: {check.detail}" for check in run.failed_checks()],
             "tool_calls": run.tool_calls, "answer": run.answer[:300]}
            for run in runs if not run.passed
        ],
    }


def format_report(summary: dict) -> str:
    lines = [
        f"Model: {summary['model']}   runs: {summary['total_runs']} ({len(summary['cases'])} cases x {summary['repeat']})",
        f"PASS RATE: {summary['pass_rate']}%  ({summary['passed_runs']}/{summary['total_runs']})",
        "",
        "By category: " + ", ".join(f"{name} {rate}%" for name, rate in summary["by_category"].items()),
        "By check:    " + ", ".join(f"{name} {rate}%" for name, rate in summary["by_check"].items()),
        f"Latency:     p50 {summary['latency_ms']['p50'] / 1000:.2f}s, p95 {summary['latency_ms']['p95'] / 1000:.2f}s",
        "Per run:     " + ", ".join(f"{name} {value}" for name, value in summary["average_per_run"].items()),
        "",
        "Cases:       " + "  ".join(f"{case_id}:{entry['status']}" for case_id, entry in summary["cases"].items()),
    ]
    if summary["failures"]:
        lines += ["", "FAILURES (python3 main.py --show-trace <trace_id> to see every step):"]
        for failure in summary["failures"]:
            lines.append(f"- {failure['case']} run {failure['run']}  trace {failure['trace_id']}")
            lines += [f"    {text}" for text in failure["failed_checks"]]
            lines.append(f"    tools:  {failure['tool_calls'] or 'none'}")
            lines.append(f"    answer: {failure['answer'][:160]}")
    return "\n".join(lines)


def compare(current: dict, baseline: dict) -> tuple[str, bool]:
    """Text describing the change since the baseline, and True if anything got WORSE."""
    worse_order = {"pass": 0, "flaky": 1, "fail": 2}
    regressions, improvements = [], []
    for case_id, entry in current["cases"].items():
        before = baseline.get("cases", {}).get(case_id, {}).get("status")
        if before is None or before == entry["status"]:
            continue
        change = f"{case_id}: {before} -> {entry['status']}"
        (regressions if worse_order[entry["status"]] > worse_order[before] else improvements).append(change)
    delta = round(current["pass_rate"] - baseline.get("pass_rate", 0), 1)
    lines = [f"Compared with baseline ({baseline.get('model')}, {baseline.get('created_at')}): "
             f"pass rate {baseline.get('pass_rate')}% -> {current['pass_rate']}% ({delta:+}%)"]
    lines += [f"  REGRESSION  {text}" for text in regressions]
    lines += [f"  improved    {text}" for text in improvements]
    if not regressions and not improvements:
        lines.append("  no case changed status")
    return "\n".join(lines), bool(regressions)


def save_report(summary: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def load_report(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
