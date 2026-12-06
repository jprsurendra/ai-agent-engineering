from pathlib import Path

import pytest

from rag import HashingEmbedder, build_retriever

HERE = Path(__file__).resolve().parent.parent
HELP_CENTER = HERE / "help_center"
GOLDEN = HERE / "evals" / "golden.jsonl"

# The test embedder knows a few synonyms, so "vector" search can find what BM25 cannot
# (a real embedding model learns these from data).
SYNONYMS = {"swap": "exchange", "bigger": "size", "shoes": "footwear", "close": "delete", "deducted": "debited",
            "amount": "money", "cash": "cod", "permanently": "account"}


@pytest.fixture(scope="session")
def retriever():
    return build_retriever(HELP_CENTER, HashingEmbedder(synonyms=SYNONYMS))
