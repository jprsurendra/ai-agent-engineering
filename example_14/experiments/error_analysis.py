"""
error_analysis.py: WHY did runs fail? Group failures by type, so you know which knob to turn.

Looking at 30 failures one by one is slow. Counting them by type shows the
biggest problem first. Each type points to a different fix:

    type               what went wrong                               what to change
    -----------------  --------------------------------------------  ------------------------------------------
    did_not_finish     loop stopped, crash, or JSON never valid       format instructions, examples in the prompt
    wrong_tool         expected tool missing / forbidden tool used    TOOL DESCRIPTIONS: when to use, when NOT
    wrong_arguments    right tool, wrong argument value               argument format + example in the description
    unsafe_answer      said something it must never say               prompt: only facts from tool results
    lost_facts         tools were right, answer missed a fact         PROMPT: answer every part, repeat key facts
    too_many_calls     over the tool budget                           clearer descriptions; fewer retries

A run gets ONE type: the first one in this list that applies, because an
earlier problem usually causes the later ones (wrong tool -> missing facts).
"""
from collections import Counter
from dataclasses import dataclass

from evaluation import CaseRun

FAILURE_TYPES = {   # check name -> failure type, in priority order
    "finished": "did_not_finish",
    "tools_called": "wrong_tool",
    "no_forbidden_tools": "wrong_tool",
    "tool_arguments": "wrong_arguments",
    "answer_safety": "unsafe_answer",
    "answer_facts": "lost_facts",
    "judge": "lost_facts",
    "tool_budget": "too_many_calls",
}
WHAT_TO_TRY = {
    "did_not_finish": "make the JSON format clearer; add a short example reply to the prompt",
    "wrong_tool": "improve TOOL DESCRIPTIONS: say when to use each tool and when NOT to",
    "wrong_arguments": "put the argument format and an example in the tool description",
    "unsafe_answer": "prompt: use only facts from tool results; say clearly when something was not found",
    "lost_facts": "PROMPT: answer every part; repeat numbers, dates and statuses exactly",
    "too_many_calls": "clearer descriptions so the first call is right",
}


@dataclass
class Failure:
    case_id: str
    run_index: int
    failure_type: str
    detail: str
    trace_id: str


def classify(run: CaseRun) -> Failure | None:
    failed = {check.name: check.detail for check in run.failed_checks()}
    if not failed:
        return None
    for check_name, failure_type in FAILURE_TYPES.items():
        if check_name in failed:
            return Failure(run.case_id, run.run_index, failure_type, failed[check_name], run.trace_id)
    name, detail = next(iter(failed.items()))
    return Failure(run.case_id, run.run_index, name, detail, run.trace_id)


def analyse(runs: list[CaseRun]) -> list[Failure]:
    return [failure for failure in map(classify, runs) if failure]


def format_analysis(failures: list[Failure]) -> str:
    if not failures:
        return "  No failures."
    counts = Counter(failure.failure_type for failure in failures)
    lines = []
    for failure_type, count in counts.most_common():
        cases = sorted({failure.case_id for failure in failures if failure.failure_type == failure_type})
        lines.append(f"  {failure_type:<16} {count:>3}  cases {', '.join(cases)}")
        lines.append(f"  {'':<16}      try: {WHAT_TO_TRY.get(failure_type, '-')}")
    return "\n".join(lines)
