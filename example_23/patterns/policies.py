"""
policies.py: loads the shop's policy documents as SECTIONS.

    "Returns and Refunds Policy > Return window" -> "Most items can be returned within 10 days ..."

The writer is given these sections; the critic, and the code checks, use the same sections
to decide whether a reply is supported by policy. One source of truth for everyone.
"""
from pathlib import Path


class PolicyLibrary:
    def __init__(self, folder: Path):
        self.sections: dict[str, str] = {}
        for path in sorted(Path(folder).glob("*.md")):
            title, current, lines = path.stem, None, []
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("# "):
                    title = line[2:].strip()
                elif line.startswith("## "):
                    if current:
                        self.sections[f"{title} > {current}"] = " ".join(lines).strip()
                    current, lines = line[3:].strip(), []
                elif line.strip():
                    lines.append(line.strip())
            if current:
                self.sections[f"{title} > {current}"] = " ".join(lines).strip()
        if not self.sections:
            raise ValueError(f"no policy sections found in {folder}")

    @property
    def full_text(self) -> str:
        return " ".join(self.sections.values())

    def as_prompt(self) -> str:
        """All sections, each with its name, for the writer's and the critic's prompts."""
        return "\n\n".join(f"[{name}]\n{text}" for name, text in self.sections.items())
