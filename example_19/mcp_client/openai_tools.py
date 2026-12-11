"""
openai_tools.py: turn the MCP server's tool list into the `tools` field of a chat request.

    MCP tool                                   OpenAI chat "tools" entry
    name: "get_order_status"            ──►    {"type": "function",
    description: "Current status ..."           "function": {"name": "get_order_status",
    input_schema: {JSON schema}                              "description": "Current status ...",
                                                             "parameters": {JSON schema}}}

Both sides speak JSON Schema, so this is mostly copying. Two small clean-ups:
    "title" keys     Pydantic adds a title to every field ("Order Id"). The model does not need
                     them, and every one costs prompt tokens on EVERY request.
    empty schema     a tool with no arguments still needs {"type": "object", "properties": {}}.

The schema tells the model what to send. It does NOT make the model obey: the arguments
still come back as text the model wrote, and the server still validates them.
"""
from typing import Any


def _without_titles(schema: Any) -> Any:
    if isinstance(schema, dict):
        return {key: _without_titles(value) for key, value in schema.items()
                if not (key == "title" and isinstance(value, str))}
    if isinstance(schema, list):
        return [_without_titles(item) for item in schema]
    return schema


def openai_tools(toolbox, descriptions: dict[str, str] | None = None) -> list[dict]:
    """The `tools` list for LLMClient.chat(), from a connected McpToolbox (sorted by name, like the menu).
    descriptions: optional replacements, the same idea as example 14's DescribedToolbox."""
    tools = []
    for name in toolbox.tool_names:
        tool = toolbox.tools[name]
        parameters = _without_titles(tool.input_schema or {}) or {}
        parameters.setdefault("type", "object")
        parameters.setdefault("properties", {})
        description = (descriptions or {}).get(name, tool.description or "")
        tools.append({"type": "function",
                      "function": {"name": name, "description": description.strip(), "parameters": parameters}})
    return tools
