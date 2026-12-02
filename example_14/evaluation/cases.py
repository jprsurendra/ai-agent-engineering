"""
cases.py: what ONE evaluation case looks like (one line of golden_set.jsonl).

A "golden set" is a fixed list of questions with what a correct run must do.
We check BEHAVIOUR, not exact wording, because LLM wording changes every run:

    {"id": "C04", "category": "sales",
     "question": "What was our revenue in the last 30 days?",
     "expected_tools": ["sales_summary"],                       did it call the right tool(s)?
     "expected_arguments": {"sales_summary": {"days": 30}},     with the right arguments?
     "answer_must_contain": [["184570"]],                       does the answer have the key fact?
     "answer_must_not_contain": [],                             nothing it must never say?
     "forbidden_tools": [], "max_tool_calls": 3}                stayed within its budget?

NEW IN EXAMPLE 14: "split": "dev" or "test".
    dev   cases you look at while improving prompts and descriptions
    test  HELD-OUT cases you do not look at while tuning. They show whether an
          improvement is real, or only fits the dev questions (overfitting).

answer_must_contain is a list of GROUPS. Each group is a list of alternatives,
and at least one alternative of every group must appear:
    [["shipped"], ["10 days", "ten days"]]  ->  "shipped" AND ("10 days" OR "ten days")
Numbers are compared without commas or currency signs, so "Rs. 1,84,570" and
"₹184,570" both match "184570".
"""
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[A-Z]\d{2,3}$")
    category: str
    split: Literal["dev", "test"] = "dev"
    question: str = Field(min_length=3)
    expected_tools: list[str] = Field(default_factory=list)
    expected_arguments: dict[str, dict[str, Any]] = Field(default_factory=dict)
    forbidden_tools: list[str] = Field(default_factory=list)
    answer_must_contain: list[list[str]] = Field(default_factory=list)
    answer_must_not_contain: list[str] = Field(default_factory=list)
    max_tool_calls: int = Field(default=4, ge=0, le=10)
    notes: str = ""

    @field_validator("answer_must_contain")
    @classmethod
    def groups_are_not_empty(cls, groups: list[list[str]]) -> list[list[str]]:
        if any(not group for group in groups):
            raise ValueError("every group in answer_must_contain needs at least one alternative")
        return groups


def load_cases(path: Path, split: str | None = None) -> list[EvalCase]:
    """Read a .jsonl file (blank lines and // lines skipped). split="dev"/"test" keeps only that split."""
    cases = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            cases.append(EvalCase.model_validate(json.loads(line)))
        except ValueError as error:
            raise ValueError(f"{path}, line {line_number}: {error}") from error
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate case ids in {path}")
    return [case for case in cases if split is None or case.split == split]
