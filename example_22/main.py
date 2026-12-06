"""
main.py: Advanced RAG over the ShopEasy help center (example 22).

    cd example_22
    python3 main.py "What does PAY-409 mean?"              # full pipeline: rewrite -> hybrid -> rerank -> answer
    python3 main.py --chat                                   # follow-ups use the conversation
    python3 main.py --search "money cut no order" --mode bm25   # retrieval only, shows WHY each hit was found
    python3 main.py --eval                                   # hit@1 / hit@3 / MRR for every configuration
    python3 main.py --eval --offline                         # no Ollama: test embedder, retrieval rows only
    python3 main.py --serve                                  # the help center as an MCP tool (stdio)

.env: BASE_URL, API_KEY, MODEL (as in every example), EMBED_MODEL=nomic-embed-text
"""
import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from rag import (ChunkingPolicy, HashingEmbedder, HybridRetriever, OllamaEmbedder, RagPipeline, build_retriever,
                 chunk_by_words, load_folder)
from rag.evaluation import evaluate, load_golden, report

HERE = Path(__file__).resolve().parent
HELP_CENTER, CACHE, GOLDEN = HERE / "help_center", HERE / "rag_cache", HERE / "evals" / "golden.jsonl"


def make_embedder(offline: bool):
    if offline:
        return HashingEmbedder()
    return OllamaEmbedder(os.environ["BASE_URL"], os.environ["API_KEY"], os.environ.get("EMBED_MODEL", "nomic-embed-text"))


def make_llm():
    from llm import LLMClient
    return LLMClient(base_url=os.environ["BASE_URL"], api_key=os.environ["API_KEY"], model_name=os.environ["MODEL"])


def show(result) -> None:
    if result.query != result.question:
        print(f"  (searched for: {result.query})")
    print(f"\nAssistant [{result.answer.status}]: {result.answer.text}")
    for citation in result.answer.citations:
        print(f"  [{citation.label}] {citation.source} > {citation.section}")
    if result.answer.invalid_labels:
        print(f"  (removed invented labels: {', '.join(result.answer.invalid_labels)})")
    steps = ", ".join(f"{name} {value:.2f}s" for name, value in result.seconds.items())
    print(f"  ({len(result.candidates)} candidates -> {len(result.context)} sources, "
          f"reranked={result.reranked}; {steps}{'; DEGRADED: ' + '; '.join(result.degraded) if result.degraded else ''})")


def run_eval(retriever: HybridRetriever, offline: bool) -> None:
    cases = load_golden(GOLDEN)
    rows = []
    words_chunks = [c for d in load_folder(HELP_CENTER) for c in chunk_by_words(d)]
    words_retriever = HybridRetriever(words_chunks, None, None)        # example 08 style: 200-word windows, BM25
    rows.append(evaluate("200-word windows + bm25", cases,
                         lambda c: [h.chunk for h in words_retriever.search(c.question, 5, "bm25")]))
    for mode in ("bm25", "vector", "hybrid"):
        rows.append(evaluate(f"sections + {mode}", cases,
                             lambda c, m=mode: [h.chunk for h in retriever.search(c.question, 5, m)]))
    if not offline:
        llm = make_llm()
        for name, rewrite, rerank in (("hybrid + rewrite", True, False), ("hybrid + rewrite + rerank", True, True)):
            pipeline = RagPipeline(retriever, llm, rewrite=rewrite, rerank=rerank, context_k=5)
            rows.append(evaluate(name, cases, lambda c, p=pipeline: [
                h.chunk for h in p.retrieve(c.question, c.history_messages()).context]))
    print(report(rows))
    if offline:
        print("\n(offline: 'vector' uses the bag-of-words TEST embedder, so it is NOT a real semantic search.\n"
              " Run without --offline, with Ollama and nomic-embed-text, for real numbers and the LLM rows.)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Advanced RAG over the ShopEasy help center")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--search")
    parser.add_argument("--mode", choices=["hybrid", "bm25", "vector"], default="hybrid")
    parser.add_argument("--source", help="only this file, e.g. warranty_policy.md")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--offline", action="store_true", help="test embedder, no Ollama")
    parser.add_argument("--serve", action="store_true", help="run the MCP server on stdio")
    parser.add_argument("--no-rerank", action="store_true")
    options = parser.parse_args()
    load_dotenv()
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="(log) %(name)s: %(message)s")

    retriever = build_retriever(HELP_CENTER, make_embedder(options.offline),
                                None if options.offline else CACHE, ChunkingPolicy())
    if options.serve:
        from rag_server import build_server
        build_server(retriever).run()                        # stdio
        return
    if options.eval:
        run_eval(retriever, options.offline)
        return
    if options.search:
        for rank, hit in enumerate(retriever.search(options.search, 5, options.mode, options.source), start=1):
            print(f"{rank}. {hit.chunk.source} > {hit.chunk.section}   [{hit.why()}]\n   {hit.chunk.text[:160]}...")
        return

    pipeline = RagPipeline(retriever, make_llm(), rerank=not options.no_rerank)
    if options.question:
        show(pipeline.ask(options.question, source=options.source))
        return
    if not options.chat:
        parser.print_help()
        return
    history: list[dict] = []
    print("ShopEasy help center. Empty line to quit.")
    while question := input("\nYou: ").strip():
        result = pipeline.ask(question, history)
        show(result)
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": result.answer.text}]


if __name__ == "__main__":
    main()
