"""document_loader.py: reads the knowledge base (every .md and .txt file in a folder)."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    source: str  # file name, shown in citations, e.g. "returns_and_refunds.md"
    text: str


def load_documents(folder: Path) -> list[Document]:
    """All .md and .txt files, sorted by name so the order (and the cache) is stable."""
    files = sorted(list(Path(folder).glob("*.md")) + list(Path(folder).glob("*.txt")))
    return [Document(source=file.name, text=file.read_text(encoding="utf-8")) for file in files]
