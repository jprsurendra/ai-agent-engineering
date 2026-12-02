"""
citation_checker.py: checks the citations in an answer, with plain code.

An answer is only as trustworthy as its citations. LLMs sometimes:
    - cite a source that does not exist ("[7]" when there are only 4 sources)
    - write sentences without any citation (often the made-up ones)

This checker finds both. The research agent sends the problems back to the LLM
once to fix them (the same self-correction idea as examples 06 and 07).
"""
import re
from dataclasses import dataclass, field

CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [1]  [2][3]  [1, 2]


@dataclass
class CitationReport:
    cited_numbers: set[int] = field(default_factory=set)
    invalid_numbers: set[int] = field(default_factory=set)
    sentences_without_citation: list[str] = field(default_factory=list)

    @property
    def problems(self) -> list[str]:
        problems = []
        if self.invalid_numbers:
            problems.append(f"these source numbers do not exist: {sorted(self.invalid_numbers)}")
        for sentence in self.sentences_without_citation:
            problems.append(f'no source number after: "{sentence}"')
        return problems

    @property
    def is_valid(self) -> bool:
        return not self.problems


def split_sentences(text: str) -> list[str]:
    """Split after . ! ? or a citation, keeping the citation with its sentence."""
    parts = re.split(r"(?<=[.!?\]])\s+(?=[A-Z0-9\"'(ऀ-ॿ])", text.strip())
    return [part.strip() for part in parts if len(part.strip()) > 1]


def check_citations(answer: str, source_count: int) -> CitationReport:
    report = CitationReport()
    for match in CITATION_PATTERN.finditer(answer):
        for number in match.group(1).split(","):
            number = int(number)
            report.cited_numbers.add(number)
            if not 1 <= number <= source_count:
                report.invalid_numbers.add(number)

    for sentence in split_sentences(answer):
        if not CITATION_PATTERN.search(sentence):
            report.sentences_without_citation.append(sentence)
    return report


def remove_invalid_citations(answer: str, source_count: int) -> str:
    """Last resort: delete citation markers that point to sources that do not exist."""
    def keep_valid(match: re.Match) -> str:
        numbers = [n.strip() for n in match.group(1).split(",") if 1 <= int(n) <= source_count]
        return f"[{', '.join(numbers)}]" if numbers else ""
    return CITATION_PATTERN.sub(keep_valid, answer)
