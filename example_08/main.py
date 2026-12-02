"""
main.py: Research & Synthesis Agent (mini RAG with citations).

How to run (from inside this folder):
    cd example_08
    python3 main.py            # sample questions
    python3 main.py --chat     # ask your own questions (type 'quit' to stop)
    python3 -m pytest -q       # tests, no Ollama needed

Needs:
    ollama pull nomic-embed-text           (the embedding model)
    .env with BASE_URL, API_KEY, MODEL     (EMBEDDING_MODEL is optional, default nomic-embed-text)

The knowledge base is every .md/.txt file in documents/. Add your own files there;
the index is rebuilt automatically when any document changes.
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from knowledge import Retriever, VectorIndex, load_documents, split_into_chunks
from llm import EmbeddingClient, LLMClient
from research import QueryPlanner, ResearchAgent, ResearchAnswer

HERE = Path(__file__).parent
DOCUMENTS_FOLDER = HERE / "documents"
INDEX_CACHE_FILE = HERE / "index_cache.json"

SAMPLE_QUESTIONS = [
    "How many days do I have to return an item, and when will I get my money back?",
    "I paid for an order partly with ShopEasy Coins. If I return it, what happens to the coins?",
    "My office chair's gas lift stopped working after 4 months. Is it covered, and how do I claim?",
    "Can I add my company GSTIN after the invoice has been generated?",
    "What was ShopEasy's total revenue last year?",  # not in the documents
]


def build_agent() -> ResearchAgent:
    base_url, api_key = os.environ["BASE_URL"], os.environ["API_KEY"]
    llm_client = LLMClient(base_url=base_url, api_key=api_key, model_name=os.environ["MODEL"])
    embedding_client = EmbeddingClient(base_url=base_url, api_key=api_key,
                                       model_name=os.getenv("EMBEDDING_MODEL", "nomic-embed-text"))

    documents = load_documents(DOCUMENTS_FOLDER)
    chunks = [chunk for document in documents for chunk in split_into_chunks(document)]
    print(f"Knowledge base: {len(documents)} documents, {len(chunks)} chunks")
    index = VectorIndex.build_or_load(chunks, embedding_client, INDEX_CACHE_FILE)

    retriever = Retriever(embedding_client, index, top_k=4, min_score=0.5)
    return ResearchAgent(llm_client, retriever, QueryPlanner(llm_client))


def print_answer(answer: ResearchAnswer):
    print(f"\nAnswer : {answer.text}")
    cited = answer.cited_sources()
    if cited:
        print("Sources:")
        for number, hit in cited:
            print(f"   [{number}] {hit.chunk.source} > {hit.chunk.section}   (similarity {hit.score:.2f})")
    for problem in answer.citation_problems:
        print(f"   WARNING: {problem}")


if __name__ == "__main__":
    load_dotenv()
    agent = build_agent()

    if "--chat" in sys.argv:
        print("Ask about returns, refunds, shipping, coins, warranty or GST invoices. Type 'quit' to stop.")
        while (question := input("\nYou    : ").strip()).lower() not in {"quit", "exit"}:
            if question:
                print_answer(agent.research(question))
    else:
        for question in SAMPLE_QUESTIONS:
            print("\n" + "=" * 90)
            print(f"You    : {question}")
            print_answer(agent.research(question))
