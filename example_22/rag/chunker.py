"""
chunker.py: structure-aware chunking.

    rule 1  a chunk never crosses a SECTION (heading) boundary
    rule 2  a chunk never ends in the middle of a SENTENCE
    rule 3  overlap = whole sentences from the end of the previous chunk (only inside one section)

Our help-center sections are short, so most sections become exactly one chunk. A long section
(the payment FAQ) is split by sentences, with overlap, so no chunk is larger than max_words.

Why not just "200 words, overlap 50" (example 08)? Measure it: main.py --eval --chunker words
shows the difference on the golden set.
"""
import re
from dataclasses import dataclass

from .documents import Chunk, Document, text_hash

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")


@dataclass(frozen=True)
class ChunkingPolicy:
    max_words: int = 80
    overlap_words: int = 20

    def __post_init__(self):
        if not 0 <= self.overlap_words < self.max_words:
            raise ValueError("need 0 <= overlap_words < max_words")


def sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_END.split(text) if s.strip()]


def _count(parts: list[str]) -> int:
    return sum(len(part.split()) for part in parts)


def chunk_document(document: Document, policy: ChunkingPolicy = ChunkingPolicy()) -> list[Chunk]:
    chunks: list[Chunk] = []

    def emit(section: str, parts: list[str]) -> None:
        text = " ".join(parts)
        digest = text_hash(f"{document.title} > {section}\n{text}")
        chunks.append(Chunk(f"{document.source}::{digest[:12]}", document.source, document.title, section, text))

    for section in document.sections:
        current: list[str] = []
        for sentence in (s for paragraph in section.paragraphs for s in sentences(paragraph)):
            if current and _count(current) + len(sentence.split()) > policy.max_words:
                emit(section.heading, current)
                tail: list[str] = []
                for previous in reversed(current):                  # whole sentences as overlap
                    if _count(tail) + len(previous.split()) > policy.overlap_words:
                        break
                    tail.insert(0, previous)
                current = tail
            current.append(sentence)
        if current:
            emit(section.heading, current)
    return chunks


def chunk_by_words(document: Document, size: int = 200, overlap: int = 50) -> list[Chunk]:
    """Example 08's way, kept ONLY to compare in the eval: fixed windows over the whole file."""
    words = " ".join(p for s in document.sections for p in s.paragraphs).split()
    chunks = []
    for start in range(0, max(len(words) - overlap, 1), size - overlap):
        text = " ".join(words[start:start + size])
        digest = text_hash(text)
        chunks.append(Chunk(f"{document.source}::w{digest[:11]}", document.source, document.title, document.title, text))
    return chunks


def chunk_all(documents: list[Document], policy: ChunkingPolicy = ChunkingPolicy()) -> list[Chunk]:
    return [chunk for document in documents for chunk in chunk_document(document, policy)]
