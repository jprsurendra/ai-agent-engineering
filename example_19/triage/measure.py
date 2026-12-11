"""
measure.py: run both extractors on the labeled messages and compare them.

    python3 main.py --triage                 # on your model (needs .env)

Per extractor:
    valid      the first reply passed Pydantic
    repaired   the first reply was refused, the repair passed
    failed     both refused (or no repair allowed)
    category / priority / order_id   share of messages where the field matches the label
                                     (a failed message counts as wrong for every field)
    LLM calls, prompt tokens         what it cost
The labels are small and hand-made: read the per-message rows, not only the totals.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

from .extractors import JsonPromptTriage, StructuredTriage, TriageResult

MESSAGES = Path(__file__).resolve().parent / "messages.jsonl"
FIELDS = ("category", "priority", "order_id")


def load_messages(path: Path = MESSAGES) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip() and not line.lstrip().startswith("//")]


class CountingLLM:
    """Wraps an LLM client: counts calls and prompt tokens (from the provider's usage)."""

    def __init__(self, llm_client):
        self.llm_client, self.calls, self.prompt_tokens = llm_client, 0, 0

    def chat(self, messages, **options):
        reply = self.llm_client.chat(messages, **options)
        self.calls += 1
        self.prompt_tokens += (reply.usage or {}).get("prompt_tokens") or 0
        return reply


@dataclass
class Score:
    name: str
    rows: list[tuple[str, TriageResult, dict]] = field(default_factory=list)
    calls: int = 0
    prompt_tokens: int = 0

    def count(self, outcome: str) -> int:
        return sum(1 for _, result, _ in self.rows if result.outcome == outcome)

    def accuracy(self, name: str) -> float:
        right = sum(1 for _, result, expected in self.rows
                    if result.triage is not None and getattr(result.triage, name) == expected[name])
        return right / len(self.rows) if self.rows else 0.0


def measure(name: str, extractor_class, llm_client, messages: list[dict]) -> Score:
    counter = CountingLLM(llm_client)
    extractor = extractor_class(counter)
    score = Score(name)
    for item in messages:
        score.rows.append((item["id"], extractor.triage(item["message"]), item["expected"]))
    score.calls, score.prompt_tokens = counter.calls, counter.prompt_tokens
    return score


def compare(llm_client, messages: list[dict] | None = None) -> list[Score]:
    messages = messages or load_messages()
    return [measure("json_prompt", JsonPromptTriage, llm_client, messages),
            measure("structured", StructuredTriage, llm_client, messages)]


def format_comparison(scores: list[Score]) -> str:
    lines = [f"{'extractor':<12} {'valid':>5} {'repaired':>8} {'failed':>6} {'category':>8} {'priority':>8} "
             f"{'order_id':>8} {'calls':>5} {'tokens':>7}"]
    for s in scores:
        lines.append(f"{s.name:<12} {s.count('valid'):>5} {s.count('repaired'):>8} {s.count('failed'):>6} "
                     + " ".join(f"{s.accuracy(f):>8.0%}" for f in FIELDS) + f" {s.calls:>5} {s.prompt_tokens:>7}")
    lines.append("")
    for s in scores:
        for case_id, result, expected in s.rows:
            got = {f: getattr(result.triage, f) for f in FIELDS} if result.triage else {}
            wrong = [f for f in FIELDS if got.get(f, "-") != expected[f]]
            if result.outcome != "valid" or wrong:
                lines.append(f"  {s.name:<12} {case_id} {result.outcome:<8} wrong: {', '.join(wrong) or '-'}"
                             + (f"  refused: {result.errors[0][:80]}" if result.errors else ""))
    return "\n".join(lines)
