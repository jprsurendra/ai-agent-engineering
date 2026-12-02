"""
tool_registry.py: the list of things the agent is allowed to do (same idea as example 04).

NEW IN EXAMPLE 09: tools can raise NoResultsFound.
    "No hotel under Rs. 1000" is not a bug, it is a normal answer that the PLAN cannot
    continue as written. The executor reports it as a FAILED step, and the agent
    re-plans with this new information.
"""

NO_ARGUMENTS = "{}"


class NoResultsFound(Exception):
    """A tool worked correctly but found nothing that matches. The message says what WAS found."""


class ToolRegistry:
    def __init__(self, *tool_definitions: dict):
        # tool name -> (python function, when-to-use, arguments example)
        self.registered_tools: dict[str, tuple] = {}
        for tool_definition in tool_definitions:
            self.register_tool(**tool_definition)

    def register_tool(self, tool_name: str, tool_function, when_to_use: str, arguments_example: str = NO_ARGUMENTS):
        if tool_name in self.registered_tools:
            raise ValueError(f"Tool '{tool_name}' is already registered")
        self.registered_tools[tool_name] = (tool_function, when_to_use, arguments_example)

    def is_registered(self, tool_name: str) -> bool:
        return tool_name in self.registered_tools

    def execute_tool(self, tool_name: str, arguments: dict | None = None) -> str:
        tool_function, _, _ = self.registered_tools[tool_name]
        return tool_function(**(arguments or {}))

    def build_tool_menu_for_llm(self) -> str:
        lines = []
        for tool_name, (_, when_to_use, arguments_example) in self.registered_tools.items():
            line = f"- {tool_name}: use when {when_to_use}"
            if arguments_example != NO_ARGUMENTS:
                line += f". arguments: {arguments_example}"
            lines.append(line)
        return "\n".join(lines)
