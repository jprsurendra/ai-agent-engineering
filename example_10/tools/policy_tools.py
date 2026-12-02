"""
policy_tools.py: the tool of the POLICY agent: search the shop's policy documents.

In example 08 this was a full RAG agent with embeddings. Here a simple word-overlap
search keeps this example offline and focused on how the agents work together.
You could plug the example 08 retriever in here without changing any other agent.
"""
import re
from pathlib import Path

from .decorator import agent_tool
from .tool_registry import NoResultsFound

POLICY_TOOLS: list[dict] = []
POLICY_FOLDER = Path(__file__).resolve().parent.parent / "policies"
STOP_WORDS = {"the", "a", "an", "is", "are", "of", "to", "and", "or", "in", "on", "for", "it", "my", "i",
              "do", "can", "be", "with", "what", "how", "when", "will", "if", "you", "your", "our", "we"}


def _load_sections() -> list[tuple[str, str, str]]:
    """[(file name, section heading, section text), ...] from every policy document."""
    sections = []
    for file in sorted(POLICY_FOLDER.glob("*.md")):
        for block in re.split(r"\n(?=## )", file.read_text(encoding="utf-8")):
            lines = block.strip().splitlines()
            if lines and lines[0].startswith("## "):
                sections.append((file.name, lines[0][3:].strip(), " ".join(" ".join(lines[1:]).split())))
    return sections


SECTIONS = _load_sections()


def _words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z]+", text.lower()) if word not in STOP_WORDS and len(word) > 2}


@agent_tool(POLICY_TOOLS, "you need the shop's rules on returns, refunds, shipping, coins, warranty or GST invoices",
            '{"query": "<a few keywords>"}')
def search_policies(query: str, max_results: int = 2) -> str:
    query_words = _words(query)
    scored = sorted(((len(query_words & _words(heading + " " + text)), file, heading, text)
                     for file, heading, text in SECTIONS), reverse=True)
    best = [row for row in scored if row[0] > 0][: max(1, min(int(max_results), 4))]
    if not best:
        raise NoResultsFound(f"no policy section matches '{query}'")
    return "\n".join(f"[{file} > {heading}] {text}" for _, file, heading, text in best)
