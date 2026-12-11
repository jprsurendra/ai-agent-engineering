"""
run_eval.py: the golden set against an agent. Correct = the RESULT matches the reference.

Reported per question: correct or not, code attempts, whether the explanation passed the
number check, seconds. Totals: accuracy, WRONG ANSWERS GIVEN (wrong and not refused: the
dangerous number), repairs, failures, plain-result fallbacks, results refused by the checks.
"""
import time
from dataclasses import dataclass

import pandas as pd

from agent.data_agent import DataAgent

from .golden import GOLDEN, Golden, check


@dataclass
class EvalRow:
    id: str
    correct: bool
    status: str
    attempts: int
    seconds: float
    trap: str
    refused: int = 0          # results the business-rule checks sent back


def run_eval(agent: DataAgent, df: pd.DataFrame, only: list[str] | None = None,
             questions: list[Golden] = GOLDEN) -> list[EvalRow]:
    rows = []
    for golden in questions:
        if only and golden.id not in only:
            continue
        start = time.perf_counter()
        answer = agent.ask(golden.question)
        refused = sum("refused by the checks" in note for note in answer.trail)
        rows.append(EvalRow(golden.id, check(golden, answer.result, golden.reference(df)), answer.status,
                            answer.attempts, time.perf_counter() - start, golden.trap, refused))
    return rows


def report(rows: list[EvalRow]) -> str:
    lines = [f"{'question':<22} {'ok':<4} {'status':<13} {'tries':>5} {'sec':>6}"]
    for row in rows:
        lines.append(f"{row.id:<22} {'yes' if row.correct else 'NO':<4} {row.status:<13} {row.attempts:>5} "
                     f"{row.seconds:>6.2f}" + (f"   trap: {row.trap}" if not row.correct and row.trap else ""))
    correct = sum(row.correct for row in rows)
    repaired = sum(row.attempts > 1 for row in rows)
    failed = sum(row.status == "failed" for row in rows)
    plain = sum(row.status == "plain_result" for row in rows)
    wrong = sum(not row.correct and row.status != "failed" for row in rows)
    lines.append(f"\naccuracy {correct}/{len(rows)}  WRONG ANSWERS GIVEN {wrong}  repaired {repaired}  failed {failed}  "
                 f"plain_result {plain}  refused_by_checks {sum(row.refused for row in rows)}  "
                 f"total {sum(row.seconds for row in rows):.1f}s")
    return "\n".join(lines)
