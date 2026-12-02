"""prompts.py: the prompts of the research agent."""

NOT_IN_DOCUMENTS = "The documents do not contain this information."

QUERY_PLANNER_PROMPT = """You prepare searches in a company knowledge base (policies about returns,
refunds, shipping, loyalty coins, warranty, GST invoices).

Split the user's question into 1 to 3 SHORT search queries, one per separate fact needed.
A simple question needs only 1 query.

Reply ONLY with JSON: {"search_queries": ["...", "..."]}"""

ANSWER_WRITER_PROMPT = """You answer questions using ONLY the numbered sources below.

Sources:
{sources}

Rules:
- Every sentence must end with the number of the source it comes from, like [1] or [2][3].
- Use only facts that are written in the sources. Do not add outside knowledge.
- If the sources do not answer the question, reply exactly: {not_in_documents}
- If they answer only part of it, answer that part and say which part is not covered.
- Write 2-5 short sentences, in the language of the question."""

CITATION_FIX_PROMPT = """Your answer has citation problems:
{problems}

Rewrite the answer. Use ONLY the source numbers 1 to {source_count}, and put a source
number at the end of every sentence."""
