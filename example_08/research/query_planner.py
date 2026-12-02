"""
query_planner.py: splits one question into a few focused search queries.

    "I paid partly with coins. If I return the order, what happens to the coins
     and when do I get the rest of my money?"

        -> ["return order paid with coins", "refund timeline"]

One search for the whole question would mix two topics into one embedding and
might find only one of them. One search per fact finds both.
"""
import json

from llm import LLMClient
from .prompts import QUERY_PLANNER_PROMPT


class QueryPlanner:
    def __init__(self, llm_client: LLMClient, max_queries: int = 3):
        self.llm_client = llm_client
        self.max_queries = max_queries

    def plan(self, question: str) -> list[str]:
        """Return 1 to max_queries search queries. Falls back to the question itself on any problem."""
        llm_reply = self.llm_client.send_prompt(QUERY_PLANNER_PROMPT, question)
        try:
            data = json.loads(llm_reply[llm_reply.index("{"): llm_reply.rindex("}") + 1])
            queries = [str(query).strip() for query in data["search_queries"] if str(query).strip()]
        except (ValueError, KeyError, TypeError):
            queries = []

        if not queries:
            print("      planner reply not usable -> searching with the question itself")
            return [question]
        return queries[: self.max_queries]
