"""
server.py: the ShopEasy MCP SERVER.

MCP (Model Context Protocol) is a standard way for an AI app to discover and
call tools that live in ANOTHER program. Until now, every example imported its
tools as Python functions. Here the tools live in a separate process:

    ┌────────────── your agent (main.py) ──────────────┐          ┌──── this server ────┐
    │  LLM  <->  McpToolAgent  <->  MCP Client          │ ◄──────► │  MCPServer "shopeasy" │
    └───────────────────────────────────────────────────┘  stdio   │  tools + resources    │
                                                          (JSON-RPC)└──────────────────────┘

Any MCP client can use this server: our agent, Claude Desktop, the MCP Inspector, an IDE.
Write the tools once, use them everywhere.

What the server offers:
    TOOLS      functions the model may CALL       (get_order_status, sales_summary, ...)
    RESOURCES  documents the app may READ         (policy://returns_and_refunds, ...)

(Example 15: the docstrings below are the winning descriptions from example 14.)

How the client learns about a tool:
    name         -> the function name
    description  -> the function's docstring            (the LLM reads this, so write it well)
    input schema -> built from the type hints           (order_id: str -> {"type": "string"})
    The SDK also checks the arguments against that schema before the function runs.

IMPORTANT for stdio servers: NEVER print() to stdout. stdout carries the protocol
messages; one stray print breaks the connection. Logs go to stderr.

Run it on its own (it waits for a client on stdin/stdout):
    python3 run_server.py
"""
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import shop_data

server = MCPServer(
    "shopeasy",
    instructions="Customer service tools for the ShopEasy online shop. All tools are read-only.",
    log_level="ERROR",   # keep the client's terminal clean; use "INFO" while debugging
)

# Every tool here only reads data. The annotation tells clients that, so a client
# can, for example, skip asking the user for confirmation. (A hint, not a guarantee.)
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True)


def run_safely(function, *arguments):
    """Turn our business errors into ToolError: the client gets a clean message, not a stack trace."""
    try:
        return function(*arguments)
    except (ValueError, LookupError) as error:
        raise ToolError(str(error)) from error


# ---------------------------------------------------------------- tools

@server.tool(annotations=READ_ONLY)
def get_order_status(order_id: str) -> str:
    """Status and delivery date of ONE order. order_id format: ORD- plus 6 digits, e.g. ORD-100001 (if the customer gives only digits, add ORD-). Not for refund questions."""
    return run_safely(shop_data.order_status_text, order_id)


@server.tool(annotations=READ_ONLY)
def check_refund_eligibility(order_id: str) -> str:
    """Whether ONE specific order can be returned or refunded NOW, and until which date. Use for 'can I return / get a refund for ORD-...'. order_id format: ORD-100001."""
    return run_safely(shop_data.refund_eligibility_text, order_id)


@server.tool(annotations=READ_ONLY)
def sales_summary(days: int) -> str:
    """Shop-wide totals for the last N days (1-365): number of sales, units, revenue. Not for one customer's order."""
    return run_safely(shop_data.sales_summary_text, days)


@server.tool(annotations=READ_ONLY)
def top_products(days: int, limit: int = 3) -> str:
    """Best-selling products by units in the last N days (1-365); limit = how many (default 3)."""
    return run_safely(shop_data.top_products_text, days, limit)


@server.tool(annotations=READ_ONLY)
def search_policies(query: str) -> str:
    """The shop's GENERAL rules: return window length, how long refunds take, shipping, coins, warranty, GST invoices. NOT for a specific order's refund eligibility: use check_refund_eligibility for that."""
    return run_safely(shop_data.search_policies_text, query)


# ---------------------------------------------------------------- resources
# A resource TEMPLATE: one handler serves policy://returns_and_refunds, policy://warranty_policy, ...
# Resources are for the APP to read (show a document, add it to a prompt);
# tools are for the MODEL to call. Our agent uses the tools; main.py --list shows both.

@server.resource("policy://{name}", mime_type="text/markdown")
def policy_document(name: str) -> str:
    """The full text of one policy document."""
    return run_safely(shop_data.read_policy, name)


@server.resource("policy://index", mime_type="text/plain")
def policy_index() -> str:
    """The names of all policy documents."""
    return "\n".join(f"policy://{name}" for name in shop_data.policy_names())
