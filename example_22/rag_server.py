"""
rag_server.py: the help center as an MCP tool, so ANY agent can use it (example 11's agent,
Claude Desktop, the MCP Inspector).

    python3 main.py --serve          # stdio server

Why a TOOL and not "always search before answering"?
    - the agent decides WHEN to search: "where is ORD-100001?" needs the orders tool, not documents
    - it can search twice with better words, and combine results with other tools
    - the same help center serves every app

The tool returns PASSAGES with [file > section] labels, not a finished answer: the calling agent
writes the reply from all its tool results, and can name the source.
The tool itself makes NO LLM call (hybrid retrieval only): fast, cheap, deterministic.

IMPORTANT for stdio servers: never print() to stdout; logs go to stderr.
"""
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from rag import HybridRetriever

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True)


def build_server(retriever: HybridRetriever, passage_chars: int = 600) -> MCPServer:
    sources = sorted({chunk.source for chunk in retriever.chunks.values()})
    server = MCPServer("shopeasy-help", instructions="ShopEasy help center search. Read-only.", log_level="ERROR")

    @server.tool(annotations=READ_ONLY)
    def search_help_center(query: str, source: str = "all", k: int = 3) -> str:
        """Search ShopEasy's help center: returns, refunds, shipping, payments and EMI, payment error codes (PAY-...), installation, exchanges, gift cards, warranty, coins, GST, account and privacy. Keep codes like PAY-409 or AC-150 exactly. source = one file name or "all". k = 1-5 passages. Not for the status of one order."""
        query = " ".join(query.split())
        if not 3 <= len(query) <= 300:
            raise ToolError("query must be 3-300 characters")
        if source != "all" and source not in sources:
            raise ToolError(f"unknown source {source!r}. Use 'all' or one of: {', '.join(sources)}")
        if not 1 <= k <= 5:
            raise ToolError("k must be between 1 and 5")
        hits = retriever.search(query, k, source=None if source == "all" else source)
        if not hits:
            return "No matching help-center passages."
        return "\n\n".join(f"[{h.chunk.source} > {h.chunk.section}]\n{h.chunk.text[:passage_chars]}" for h in hits)

    @server.resource("help://index", mime_type="text/plain")
    def help_index() -> str:
        """The help-center files."""
        return "\n".join(sources)

    return server
