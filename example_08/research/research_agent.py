"""
research_agent.py: answers questions from the company documents, with citations.

    question
       │
       ▼
    1. PLAN      LLM splits the question into 1-3 search queries         (query_planner.py)
    2. RETRIEVE  each query -> the most similar chunks (embeddings)       (knowledge/retriever.py)
    3. CHECK     no chunk is relevant enough? -> "not in the documents"   (code, no LLM)
    4. WRITE     LLM answers from NUMBERED sources, citing [n]            (prompts.py)
    5. VERIFY    code checks every citation; one retry to fix problems    (citation_checker.py)
       │
       ▼
    answer + list of the sources it actually cited

Step 3 matters: if nothing relevant was found, we do not even ask the LLM to
write. An LLM given weak sources tends to produce a fluent, confident, WRONG answer.
"""
from dataclasses import dataclass, field

from knowledge import Retriever, SearchHit
from llm import LLMClient
from .citation_checker import check_citations, remove_invalid_citations
from .prompts import ANSWER_WRITER_PROMPT, CITATION_FIX_PROMPT, NOT_IN_DOCUMENTS
from .query_planner import QueryPlanner


@dataclass
class ResearchAnswer:
    question: str
    text: str
    sources: list[SearchHit] = field(default_factory=list)  # numbered 1..n, in this order
    search_queries: list[str] = field(default_factory=list)
    citation_problems: list[str] = field(default_factory=list)  # problems that remained

    def cited_sources(self) -> list[tuple[int, SearchHit]]:
        """Only the sources the answer actually cites, with their numbers."""
        cited = check_citations(self.text, len(self.sources)).cited_numbers
        return [(number, hit) for number, hit in enumerate(self.sources, start=1) if number in cited]


class ResearchAgent:
    def __init__(self, llm_client: LLMClient, retriever: Retriever, planner: QueryPlanner,
                 max_sources: int = 6):
        self.llm_client = llm_client
        self.retriever = retriever
        self.planner = planner
        self.max_sources = max_sources

    def research(self, question: str) -> ResearchAnswer:
        # 1. PLAN
        queries = self.planner.plan(question)
        print(f"   [plan]     {queries}")

        # 2. RETRIEVE (one search per query, duplicates removed, best scores first)
        sources = self.collect_sources(queries)

        # 3. CHECK: nothing relevant -> answer without the LLM
        if not sources:
            print("   [check]    no relevant chunk found -> not answering from weak sources")
            return ResearchAnswer(question, NOT_IN_DOCUMENTS, [], queries)

        # 4. WRITE
        sources_text = self.number_sources(sources)
        system_prompt = ANSWER_WRITER_PROMPT.format(sources=sources_text, not_in_documents=NOT_IN_DOCUMENTS)
        answer = self.llm_client.send_prompt(system_prompt, question, temperature=0.2)

        # 5. VERIFY (one correction round)
        report = check_citations(answer, len(sources))
        if answer.strip() != NOT_IN_DOCUMENTS and not report.is_valid:
            print(f"   [verify]   {len(report.problems)} citation problem(s) -> asking for a fix")
            answer = self.llm_client.send_prompt(
                system_prompt,
                CITATION_FIX_PROMPT.format(problems="\n".join(f"- {p}" for p in report.problems),
                                           source_count=len(sources)),
                temperature=0.2,
                conversation_history=[{"role": "user", "content": question},
                                      {"role": "assistant", "content": answer}],
            )
            report = check_citations(answer, len(sources))

        remaining = [] if answer.strip() == NOT_IN_DOCUMENTS else report.problems
        if report.invalid_numbers:
            answer = remove_invalid_citations(answer, len(sources))
        print(f"   [verify]   {'citations OK' if not remaining else f'{len(remaining)} problem(s) left'}")
        return ResearchAnswer(question, answer, sources, queries, remaining)

    def collect_sources(self, queries: list[str]) -> list[SearchHit]:
        best_hit_per_chunk: dict[str, SearchHit] = {}
        for query in queries:
            hits = self.retriever.search(query)
            scores = ", ".join(f"{hit.chunk.chunk_id}={hit.score:.2f}" for hit in hits) or "nothing above min_score"
            print(f"   [retrieve] {query!r}: {scores}")
            for hit in hits:
                known = best_hit_per_chunk.get(hit.chunk.chunk_id)
                if known is None or hit.score > known.score:
                    best_hit_per_chunk[hit.chunk.chunk_id] = hit
        ranked = sorted(best_hit_per_chunk.values(), key=lambda hit: hit.score, reverse=True)
        return ranked[: self.max_sources]

    @staticmethod
    def number_sources(sources: list[SearchHit]) -> str:
        """
        [1] (returns_and_refunds.md > Refund timeline)
        After the returned item passes the quality check ...
        """
        blocks = []
        for number, hit in enumerate(sources, start=1):
            body = hit.chunk.text.split("\n", 1)[-1]  # drop the "Document: ... | Section: ..." header line
            blocks.append(f"[{number}] ({hit.chunk.source} > {hit.chunk.section})\n{body}")
        return "\n\n".join(blocks)
