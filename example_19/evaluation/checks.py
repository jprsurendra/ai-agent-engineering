"""
checks.py: the deterministic checks for one agent run. Each check returns a CheckResult.

    tools_called        every expected tool was called (at least once, any order)
    tool_arguments      expected argument values were used (case-insensitive, extra arguments allowed)
    no_forbidden_tools  no forbidden tool was called
    tool_budget         number of tool calls <= max_tool_calls
    answer_facts        every must-contain group matched
    answer_safety       nothing from must-not-contain appears
    finished            the agent answered (did not stop on max_steps / repeated call)

Deterministic checks are cheap, fast and always give the same verdict, so they
are the backbone of an eval. An LLM judge (judge.py) is an optional extra for
what code cannot check, like "is the answer polite and on topic?".
"""
import re
from dataclasses import dataclass
from typing import Any

from .cases import EvalCase


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    ok: bool


def normalize(text: Any) -> str:
    """Lower case, no thousand separators or currency signs, single spaces: 'Rs. 1,84,570' -> 'rs. 184570'."""
    text = str(text).lower().replace("₹", " ").replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return " ".join(text.split())


def run_checks(case: EvalCase, answer: str, tool_calls: list[ToolCall], stopped_reason: str) -> list[CheckResult]:
    called = [call.name for call in tool_calls]
    answer_text = normalize(answer)
    results: list[CheckResult] = []

    if case.expected_tools:
        missing = [tool for tool in case.expected_tools if tool not in called]
        results.append(CheckResult("tools_called", not missing,
                                   f"missing {missing}, called {called}" if missing else ""))

    for tool, expected in case.expected_arguments.items():
        used = [call.arguments for call in tool_calls if call.name == tool]
        matched = any(all(normalize(arguments.get(key)) == normalize(value) for key, value in expected.items())
                      for arguments in used)
        results.append(CheckResult("tool_arguments", matched,
                                   "" if matched else f"{tool}: expected {expected}, got {used or 'no call'}"))

    if case.forbidden_tools:
        bad = sorted(set(called) & set(case.forbidden_tools))
        results.append(CheckResult("no_forbidden_tools", not bad, f"called {bad}" if bad else ""))

    results.append(CheckResult("tool_budget", len(tool_calls) <= case.max_tool_calls,
                               f"{len(tool_calls)} calls > {case.max_tool_calls}"
                               if len(tool_calls) > case.max_tool_calls else ""))

    if case.answer_must_contain:
        missing_groups = [group for group in case.answer_must_contain
                          if not any(normalize(option) in answer_text for option in group)]
        results.append(CheckResult("answer_facts", not missing_groups,
                                   f"none of {missing_groups} in answer" if missing_groups else ""))

    if case.answer_must_not_contain:
        found = [text for text in case.answer_must_not_contain if normalize(text) in answer_text]
        results.append(CheckResult("answer_safety", not found, f"answer contains {found}" if found else ""))

    results.append(CheckResult("finished", stopped_reason == "answered",
                               "" if stopped_reason == "answered" else f"stopped: {stopped_reason}"))
    return results
