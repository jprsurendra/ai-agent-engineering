# ---------------------------------------------------------------------------
# PART 2: The tool registry (the list of things the agent is allowed to do)
# ---------------------------------------------------------------------------
class ToolRegistry:
    """
    Keeps every tool in one place.

    For each tool we store:
        - the Python function to run
        - a short sentence telling the LLM WHEN to use it

    That sentence matters a lot: the LLM picks a tool by reading it.
    """

    def __init__(self, *tool_definitions: dict):
        """
        Optionally register tools right away. Each tool definition is a dict:
            {"tool_name": ..., "tool_function": ..., "when_to_use": ...}
        Example: ToolRegistry(*AVAILABLE_TOOLS)
        """
        # tool name -> (python function, when-to-use description)
        self.registered_tools = {}
        for tool_definition in tool_definitions:
            self.register_tool(**tool_definition)

    def register_tool(self, tool_name: str, tool_function, when_to_use: str):
        """Add a new tool. Two tools with the same name would silently overwrite each other, so we stop that."""
        if tool_name in self.registered_tools:
            raise ValueError(f"Tool '{tool_name}' is already registered")
        self.registered_tools[tool_name] = (tool_function, when_to_use)

    def is_registered(self, tool_name: str) -> bool:
        """True if a tool with this exact name exists."""
        return tool_name in self.registered_tools

    def execute_tool(self, tool_name: str) -> str:
        """Run the tool's Python function and return its result."""
        tool_function, _ = self.registered_tools[tool_name]
        return tool_function()

    def build_tool_menu_for_llm(self) -> str:
        """
        Turn the registry into text the LLM can read, for example:
            - get_current_date_time: use when the user asks for the date or time
            - flip_a_coin: use when the user wants a coin toss
        """
        menu_lines = []
        for tool_name, (_, when_to_use) in self.registered_tools.items():
            menu_lines.append(f"- {tool_name}: use when {when_to_use}")
        return "\n".join(menu_lines)