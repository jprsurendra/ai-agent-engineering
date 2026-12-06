"""The help center as an MCP tool, called through a real MCP client (in memory, no subprocess)."""
import anyio
from mcp import Client

from rag_server import build_server


def call(retriever, tool, arguments):
    async def go():
        async with Client(build_server(retriever)) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            result = await client.call_tool(tool, arguments)
            index = await client.read_resource("help://index")
            text = "\n".join(block.text for block in result.content if getattr(block, "type", "") == "text")
            return tools, result.is_error, text, index.contents[0].text
    return anyio.run(go)


def test_tool_is_discovered_with_its_schema(retriever):
    tools, _, _, index = call(retriever, "search_help_center", {"query": "PAY-409"})
    schema = tools["search_help_center"].input_schema
    assert schema["required"] == ["query"] and schema["properties"]["k"]["default"] == 3
    assert tools["search_help_center"].annotations.read_only_hint
    assert "payments_and_emi.md" in index.splitlines()


def test_tool_returns_labelled_passages(retriever):
    _, error, text, _ = call(retriever, "search_help_center", {"query": "What does PAY-409 mean?", "k": 2})
    assert not error and text.startswith("[payments_and_emi.md > Payment error codes]")
    assert text.count("\n\n[") == 1                                   # k=2 passages


def test_source_filter_and_bad_arguments(retriever):
    _, error, text, _ = call(retriever, "search_help_center", {"query": "warranty", "source": "exchanges.md"})
    assert not error and "[exchanges.md >" in text and "[warranty_policy.md" not in text
    _, error, text, _ = call(retriever, "search_help_center", {"query": "warranty", "source": "../.env"})
    assert error and "unknown source" in text
    _, error, text, _ = call(retriever, "search_help_center", {"query": "warranty", "k": 50})
    assert error and "k must be" in text
