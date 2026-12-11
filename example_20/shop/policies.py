"""policies.py: keyword search over the '## ' sections of the policy files (as in example 21)."""
import re
from pathlib import Path

POLICY_FOLDER = Path(__file__).resolve().parent.parent / "policies"
STOP_WORDS = {"the", "and", "for", "can", "how", "what", "when", "with", "does", "you", "your", "are", "much",
              "want", "need", "please", "get", "back", "give", "my"}


def load_sections(folder: Path = POLICY_FOLDER) -> list[tuple[str, str]]:
    """[(title, text)] for every '## ' section of every policy file."""
    sections = []
    for path in sorted(folder.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        document = text.split("\n", 1)[0].lstrip("# ").strip()
        for block in re.split(r"\n(?=## )", text):
            if block.startswith("## "):
                heading, _, body = block.partition("\n")
                sections.append((f"{document} > {heading[3:].strip()}", " ".join(body.split())))
    return sections


def words(text: str) -> set[str]:
    """Whole words, lower case, a plural 's' removed: 'refunds' matches 'refund', 'take' never matches 'state'."""
    return {w[:-1] if w.endswith("s") and len(w) > 4 else w
            for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in STOP_WORDS}


class PolicySearch:
    """Score = words shared with the section text + 2 for each word in the section title."""

    def __init__(self, folder: Path = POLICY_FOLDER):
        self.sections = [(title, text, words(title), words(text)) for title, text in load_sections(folder)]

    def search(self, query: str, top: int = 2) -> list[tuple[str, str]]:
        asked = words(query)
        scored = [(len(asked & body) + 2 * len(asked & heading), title, text)
                  for title, text, heading, body in self.sections]
        scored = sorted((s for s in scored if s[0] > 0), key=lambda s: -s[0])
        return [(title, text) for _, title, text in scored[:top]]
