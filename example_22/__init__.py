"""
example_22: Advanced RAG over the ShopEasy help center.

    help_center/   10 Markdown documents (the 5 policies of example 11 + payments, installation, ...)
    rag/           documents, chunker, bm25, embedder, vector_index, hybrid (RRF), rewriter,
                   reranker, answer (checked citations), pipeline, evaluation
    rag_server.py  the help center as an MCP tool: search_help_center
    evals/         27 golden questions (codes, paraphrases, follow-ups, Hinglish, not-found)
    main.py        ask / chat / search / eval / serve

How to run (from inside this folder):
    python3 main.py --eval --offline     # no Ollama needed
    python3 main.py "What does PAY-409 mean?"
    python3 -m pytest -q
"""
