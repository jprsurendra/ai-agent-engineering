"""
tool_registry.py: the list of things the agent is allowed to do.

NEW IN EXAMPLE 02:
    Each tool now also says WHAT ARGUMENTS it needs, so the LLM knows
    which values to pull out of the user's question.
"""


class ToolRegistry:
    """
    Keeps every tool in one place. For each tool we store:
        - the Python function to run
        - WHEN to use it           (the LLM reads this to CHOOSE the tool)
        - an ARGUMENTS example     (the LLM reads this to FILL IN the values)
        - a short sentence telling the LLM WHEN to use it
    That sentence matters a lot: the LLM picks a tool by reading it.
    """

    def __init__(self, *tool_definitions: dict):
        """
        Optionally register tools right away. Each tool definition is a dict:
            {"tool_name": ..., "tool_function": ..., "when_to_use": ..., "arguments_example": ...}
        Example: ToolRegistry(*AVAILABLE_TOOLS)
        """
        # tool name -> (python function, when-to-use, arguments example)
        self.registered_tools = {}
        for tool_definition in tool_definitions:
            self.register_tool(**tool_definition)

    def register_tool(self, tool_name: str, tool_function, when_to_use: str, arguments_example: str = "{}"):
        """Add a new tool. Two tools with the same name would overwrite each other, so we stop that."""
        if tool_name in self.registered_tools:
            raise ValueError(f"Tool '{tool_name}' is already registered")
        self.registered_tools[tool_name] = (tool_function, when_to_use, arguments_example)

    def is_registered(self, tool_name: str) -> bool:
        """True if a tool with this exact name exists."""
        return tool_name in self.registered_tools

    def execute_tool(self, tool_name: str, arguments: dict) -> str:
        """
        Run the tool with the arguments the LLM extracted.

        **arguments unpacks a dictionary into named parameters:
            arguments = {"number_of_digits": 8}
            tool_function(**arguments)  is the same as  generate_otp(number_of_digits=8)
        """
        tool_function, _, _ = self.registered_tools[tool_name]
        if arguments: # Tools with Arguments
            return tool_function(**arguments)
        else: # Tools without Arguments
            return tool_function()

    def build_tool_menu_for_llm(self) -> str:
        """
        Turn the registry into text the LLM can read, for example:
            - generate_otp: use when the user wants a numeric OTP. arguments: {"number_of_digits": <4 to 10>}
        """
        menu_lines = []
        for tool_name, (_, when_to_use, arguments_example) in self.registered_tools.items():
            if arguments_example:
                menu_lines.append(f"- {tool_name}: use when {when_to_use}. arguments: {arguments_example}")
            else: # without Arguments
                menu_lines.append(f"- {tool_name}: use when {when_to_use}.")
        return "\n".join(menu_lines)
