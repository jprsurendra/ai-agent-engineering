"""
bm25.py (copied unchanged from example 22): keyword search done properly (the ranking behind Elasticsearch / OpenSearch), ~50 lines.

Simple word overlap (example 08's keyword score) has three problems:
    "refund?" != "refund"               punctuation sticks to the word
    "what" counts as much as "PAY-409"  it does not know which words are RARE
    long and short chunks score alike    no length normalisation

BM25 fixes all three:
    score(q, d) = sum over query words t of  idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))
    idf(t)      = ln(1 + (N - df + 0.5) / (df + 0.5))     rare words weigh more; never negative
    k1 = 1.5    repeated words stop adding score quickly
    b  = 0.75   long chunks are penalised a little

Codes stay whole: "PAY-409", "AC-150", "ORD-100001" are ONE token each. That is exactly where
keyword search beats vectors: an embedding model sees "PAY-409" and "PAY-402" as almost the same.
"""
import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
STOPWORDS = frozenset("""a an and are as at be but by can do does for from has have how i in is it its me my
of on or so that the their there this to was what when where which who why will with you your""".split())


def tokenize(text: str) -> list[str]:
    return [token for token in _TOKEN.findall(text.lower()) if token not in STOPWORDS]


class BM25:
    def __init__(self, ids: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.ids, self.k1, self.b = ids, k1, b
        self.term_counts = [Counter(tokenize(text)) for text in texts]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.average_length = sum(self.lengths) / max(len(self.lengths), 1)
        document_frequency = Counter(term for counts in self.term_counts for term in counts)
        n = len(texts)
        self.idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in document_frequency.items()}

    def search(self, query: str, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        terms = tokenize(query)
        results = []
        for chunk_id, counts, length in zip(self.ids, self.term_counts, self.lengths):
            if allowed is not None and chunk_id not in allowed:
                continue
            norm = self.k1 * (1 - self.b + self.b * length / (self.average_length or 1))
            score = sum(self.idf[t] * counts[t] * (self.k1 + 1) / (counts[t] + norm) for t in terms if counts[t])
            if score > 0:
                results.append((chunk_id, round(score, 4)))
        return sorted(results, key=lambda item: -item[1])[:k]
