"""described_toolbox.py: show the LLM a variant's tool descriptions instead of the server's."""
from typing import Any


class DescribedToolbox:
    """
    Wraps a (traced) toolbox. Only the MENU changes; calls still go to the real server.
    Unknown tool names in the overrides are an error: a typo would silently test nothing.
    """

    def __init__(self, toolbox, tool_descriptions: dict[str, str]):
        unknown = sorted(set(tool_descriptions) - set(toolbox.tool_names))
        if unknown:
            raise ValueError(f"tool_descriptions for tools the server does not have: {unknown}")
        self._toolbox = toolbox
        self.tool_descriptions = tool_descriptions

    def __getattr__(self, attribute: str) -> Any:
        return getattr(self._toolbox, attribute)

    async def call_tool(self, tool_name: str, arguments: dict):
        return await self._toolbox.call_tool(tool_name, arguments)

    def build_tool_menu_for_llm(self) -> str:
        lines = []
        for line in self._toolbox.build_tool_menu_for_llm().splitlines():
            name = line.removeprefix("- ").split(":", 1)[0]
            if name in self.tool_descriptions and " | arguments: " in line:
                arguments = line.split(" | arguments: ", 1)[1]
                line = f"- {name}: {self.tool_descriptions[name]} | arguments: {arguments}"
            lines.append(line)
        return "\n".join(lines)
