"""
data_agent.py: question -> code -> run -> (repair) -> result -> explanation -> number check.

    1. the model writes code from the schema card              (LLM)
    2. codegen.extract_code: one block, parses, sets `result`  (code)
    2b. static_check: no imports, no open/eval, no "_" attributes, no file methods (part 2)
    3. the runner executes it at a sandbox level               (code; agent/runner.py)
    3b. result_checks: ranges and known business-rule mistakes (part 3)
    4. on failure: the short error goes back, at most MAX_REPAIRS times
    5. the model explains the result                           (LLM)
    6. answer_check: numbers only from the result; one rewrite, then a plain rendering

The user always gets the code and the result table next to the explanation, so a wrong
explanation can be seen, and a wrong number can be traced to the line that made it.
"""
import logging
from dataclasses import dataclass, field
from typing import Literal, Protocol

from openai import OpenAIError

from llm.llm_json import strip_think

from .answer_check import render, unsupported_numbers
from .codegen import extract_code
from .prompts import ANSWER_SYSTEM, CODE_SYSTEM, answer_message, code_message
from .runner import RunOutcome
from .result_checks import ResultChecks
from .static_check import static_problems

log = logging.getLogger("data_agent")
MAX_REPAIRS = 2
MODEL_ERRORS = (ConnectionError, TimeoutError, OSError, OpenAIError)


class ChatModel(Protocol):
    def send_prompt(self, system_prompt: str, user_message: str, temperature: float = 0.0) -> str: ...


class Runner(Protocol):
    level: str

    def run(self, code: str) -> RunOutcome: ...


@dataclass
class DataAnswer:
    status: Literal["answered", "plain_result", "failed"]
    question: str
    answer: str
    code: str | None = None
    result: dict | None = None
    attempts: int = 0                         # code attempts (1 = no repair needed)
    trail: list[str] = field(default_factory=list)


class DataAgent:
    def __init__(self, model: ChatModel, runner: Runner, card: str, static_check: bool = True,
                 checks: ResultChecks | None = None):
        self.checks = checks                    # part 3: business rules as code checks on the result
        self.model = model
        self.runner = runner
        self.card = card
        self.static_check = static_check        # a fast "no" for honest mistakes; NOT the security boundary

    def ask(self, question: str) -> DataAnswer:
        trail: list[str] = []
        feedback: str | None = None
        code: str | None = None
        for attempt in range(1, MAX_REPAIRS + 2):
            try:
                reply = self.model.send_prompt(CODE_SYSTEM, code_message(self.card, question, feedback))
            except MODEL_ERRORS as error:
                trail.append(f"code {attempt}: model unavailable ({type(error).__name__})")
                return DataAnswer("failed", question, "The data assistant is not available right now.",
                                  code, None, attempt, trail)
            extracted = extract_code(reply)
            if extracted.code is None:
                feedback = extracted.problem
                trail.append(f"code {attempt}: rejected ({extracted.problem})")
                continue
            code = extracted.code
            if self.static_check:
                problems = static_problems(code)
                if problems:
                    feedback = "; ".join(problems[:3])
                    trail.append(f"code {attempt}: refused by the static check ({feedback})")
                    continue
            outcome = self.runner.run(code)
            if outcome.ok:
                refused = self.checks.problems(question, outcome.result) if self.checks else []
                if refused:
                    feedback = "the code ran, but the result breaks a business rule: " + "; ".join(refused)
                    trail.append(f"code {attempt}: result refused by the checks ({'; '.join(refused)})")
                    continue
                trail.append(f"code {attempt}: ran in {outcome.seconds:.2f}s ({self.runner.level})"
                             + (", checks passed" if self.checks else ""))
                return self._explain(question, code, outcome.result, attempt, trail)
            where = f" (line {outcome.line})" if outcome.line else ""
            feedback = f"{outcome.error}{where}"
            trail.append(f"code {attempt}: failed: {feedback}")
        return DataAnswer("failed", question, "I could not compute this. The last error was: " + (feedback or "?"),
                          code, None, MAX_REPAIRS + 1, trail)

    def _explain(self, question: str, code: str, result: dict, attempts: int, trail: list[str]) -> DataAnswer:
        table = render(result)
        problems: list[str] = []
        for round_ in (1, 2):
            try:
                answer = strip_think(self.model.send_prompt(ANSWER_SYSTEM, answer_message(question, table, problems),
                                                            temperature=0.2))
            except MODEL_ERRORS as error:
                trail.append(f"answer {round_}: model unavailable ({type(error).__name__})")
                break
            bad = unsupported_numbers(answer, result, question)
            if answer and not bad:
                trail.append(f"answer {round_}: ok")
                return DataAnswer("answered", question, answer, code, result, attempts, trail)
            problems = ["empty answer"] if not answer else [f"unsupported_number: {', '.join(bad)}"]
            trail.append(f"answer {round_}: rejected ({problems[0]})")
        trail.append("answer: plain result instead")
        return DataAnswer("plain_result", question, "Here is the result:\n" + table, code, result, attempts, trail)
