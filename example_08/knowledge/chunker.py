"""
chunker.py: cuts documents into small CHUNKS before embedding them.

WHY CHUNKS AND NOT WHOLE DOCUMENTS?
    1. Precision: one embedding for a whole policy mixes ten topics together. A question
       about "refund timeline" should find the refund-timeline paragraph, not the whole file.
    2. Context window: we send only the few best chunks to the LLM, not every document.
    3. Citations: a citation can point to an exact section, e.g. "returns_and_refunds.md > Refund timeline".

HOW WE CUT
    - Never across a heading: each "## Section" is cut on its own, so a chunk is about ONE topic.
    - Paragraphs are packed together up to `max_characters`.
    - Each chunk starts with "Document: ... | Section: ..." so its embedding also knows WHERE
      it comes from (a short paragraph like "It takes 5-7 days." means little on its own).
    - Overlap: when a long section needs several chunks, each new chunk repeats the previous
      paragraph, so a sentence that depends on the one before it is never cut off from it.
"""
import re
from dataclasses import dataclass

from .document_loader import Document


@dataclass(frozen=True)
class Chunk:
    chunk_id: str   # e.g. "returns_and_refunds.md#3"
    source: str     # file name
    section: str    # nearest heading, e.g. "Refund timeline"
    text: str       # the text that is embedded and shown to the LLM


def split_into_sections(text: str) -> list[tuple[str, str]]:
    """Markdown text -> [(heading, body), ...]. Text before the first heading gets the heading ''."""
    sections, heading, lines = [], "", []
    for line in text.splitlines():
        match = re.match(r"^#{1,6}\s+(.*)", line)
        if match:
            if any(l.strip() for l in lines):
                sections.append((heading, "\n".join(lines).strip()))
            heading, lines = match.group(1).strip(), []
        else:
            lines.append(line)
    if any(l.strip() for l in lines):
        sections.append((heading, "\n".join(lines).strip()))
    return sections


def split_into_chunks(document: Document, max_characters: int = 800) -> list[Chunk]:
    """One document -> a list of chunks that never cross a heading."""
    sections = split_into_sections(document.text)
    first_title = re.search(r"^#\s+(.+)$", document.text, flags=re.MULTILINE)  # the "# Title" line
    title = first_title.group(1).strip() if first_title else document.source

    groups: list[tuple[str, list[str]]] = []  # (heading, paragraphs of ONE chunk)
    for heading, body in sections:
        # A paragraph = the lines between blank lines, joined into one line.
        paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", body) if p.strip()]
        current: list[str] = []
        for paragraph in paragraphs:
            if current and len(" ".join(current + [paragraph])) > max_characters:
                groups.append((heading, current))
                current = [current[-1]]  # overlap: the next chunk repeats the last paragraph
            current.append(paragraph)
        if current:
            groups.append((heading, current))

    chunks = []
    for number, (heading, paragraphs) in enumerate(groups, start=1):
        section = heading or title
        chunks.append(Chunk(
            chunk_id=f"{document.source}#{number}",
            source=document.source,
            section=section,
            text=f"Document: {title} | Section: {section}\n" + " ".join(paragraphs),
        ))
    return chunks
