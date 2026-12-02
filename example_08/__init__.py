"""
example_08: Research & Synthesis Agent, a mini RAG with citations.

Answers questions from a folder of company documents, citing the exact section
behind every sentence, and says so when the documents do not have the answer.

    llm/        LLMClient + EmbeddingClient (nomic-embed-text)
    knowledge/  load -> chunk -> embed -> index (cached) -> retrieve
    research/   QueryPlanner, citation checker, ResearchAgent
    documents/  the knowledge base (5 sample policy documents)

How to run (from inside this folder):
    cd example_08
    python3 main.py
    python3 -m pytest -q
"""
