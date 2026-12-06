"""
documents.py: help-center files -> Documents (with their headings) -> typed Chunks.

Example 08 read each file as one long string and cut it every N words. Then a chunk can begin
in the middle of "Refund timeline" and end in the middle of "Delivery charges".
Here a Markdown file keeps its structure:

    # Returns and Refunds Policy            <- the document title
    ## Refund timeline                      <- a section: chunks never cross it
    After the returned item passes ...      <- paragraphs

A chunk id is built from its TEXT (a hash), not from its position. Re-indexing an unchanged
file gives the same ids, so the embedding cache (vector_index.py) does not embed it again.
"""
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass
class Section:
    heading: str
    paragraphs: list[str] = field(default_factory=list)


@dataclass
class Document:
    source: str                       # file name, shown in citations: "returns_and_refunds.md"
    title: str
    sections: list[Section]


@dataclass(frozen=True)
class Chunk:
    id: str                           # "returns_and_refunds.md::3f1c9a0b2d4e"
    source: str
    title: str
    section: str
    text: str

    def search_text(self) -> str:
        """What BM25 and the embedder see: the text PLUS where it comes from (a "contextual header").
        "Refund timeline" in the header helps a question that says "refund" but a text that says "money"."""
        return f"{self.title} > {self.section}\n{self.text}"

    @property
    def content_hash(self) -> str:
        return text_hash(self.search_text())


def text_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def _paragraphs(lines: list[str]) -> list[str]:
    text = "\n".join(lines)
    return [" ".join(block.split()) for block in re.split(r"\n\s*\n", text) if block.strip()]


def parse_markdown(source: str, text: str) -> Document:
    title, sections, heading, body = source, [], "", []
    for line in text.splitlines():
        match = _HEADING.match(line)
        if not match:
            body.append(line)
            continue
        if _paragraphs(body):
            sections.append(Section(heading or title, _paragraphs(body)))
        if len(match.group(1)) == 1 and title == source:
            title = match.group(2)
        heading, body = match.group(2), []
    if _paragraphs(body):
        sections.append(Section(heading or title, _paragraphs(body)))
    return Document(source, title, sections)


def load_folder(folder: Path) -> list[Document]:
    if not folder.is_dir():
        raise FileNotFoundError(f"help-center folder not found: {folder}")
    return [parse_markdown(path.name, path.read_text(encoding="utf-8")) for path in sorted(folder.glob("*.md"))]
