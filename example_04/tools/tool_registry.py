"""
tool_registry.py: the list of things ONE agent is allowed to do.

For each tool we store:
    - the Python function to run
    - WHEN to use it           (the LLM reads this to CHOOSE the tool)
    - an ARGUMENTS example     (the LLM reads this to FILL IN the values)

That "when to use" sentence matters a lot: the LLM picks a tool by reading it.
"""

NO_ARGUMENTS = "{}"  # the arguments example of a tool that needs no input


class ToolRegistry:
    """Keeps tools by name, builds the menu for the LLM, and runs a chosen tool."""

    def __init__(self, *tool_definitions: dict):
        """
        Optionally register tools right away. Each tool definition is a dict:
            {"tool_name": ..., "tool_function": ..., "when_to_use": ..., "arguments_example": ...}
        Example: ToolRegistry(*select_tools("get_current_date_time", "flip_a_coin"))
        """
        # tool name -> (python function, when-to-use, arguments example)
        self.registered_tools = {}
        for tool_definition in tool_definitions:
            self.register_tool(**tool_definition)

    def register_tool(self, tool_name: str, tool_function, when_to_use: str,
                      arguments_example: str = NO_ARGUMENTS):
        """Add a new tool. Two tools with the same name would overwrite each other, so we stop that."""
        if tool_name in self.registered_tools:
            raise ValueError(f"Tool '{tool_name}' is already registered")
        self.registered_tools[tool_name] = (tool_function, when_to_use, arguments_example)

    def is_registered(self, tool_name: str) -> bool:
        """True if a tool with this exact name exists."""
        return tool_name in self.registered_tools

    def needs_arguments(self, tool_name: str) -> bool:
        """True if the tool needs input values (its arguments example is not "{}")."""
        _, _, arguments_example = self.registered_tools[tool_name]
        return arguments_example != NO_ARGUMENTS

    def execute_tool(self, tool_name: str, arguments: dict | None = None) -> str:
        """
        Run the tool with the arguments the LLM extracted.

        **arguments unpacks a dictionary into named parameters:
            arguments = {"number_of_digits": 8}
            tool_function(**arguments)  is the same as  generate_otp(number_of_digits=8)

        An empty dict {} unpacks to nothing, so tools WITHOUT arguments
        are called as tool_function(), with no special case needed.
        """
        tool_function, _, _ = self.registered_tools[tool_name]
        return tool_function(**(arguments or {}))

    def build_tool_menu_for_llm(self, include_arguments: bool = True,
                                only_tools_without_arguments: bool = False) -> str:
        """
        Turn the registry into text the LLM can read, for example:
            - flip_a_coin: use when the user wants a coin toss (heads or tails)
            - generate_otp: use when the user wants a numeric OTP. arguments: {"number_of_digits": <4 to 10>}

        include_arguments=False gives the short form for example 1, where the LLM
        replies with only a tool name. Tools without input never show "arguments".

        only_tools_without_arguments=True lists only tools that need no input.
        Example 1 uses it: that agent cannot fill in arguments, so it should
        not even see tools that need them.
        """
        menu_lines = []
        for tool_name, (_, when_to_use, arguments_example) in self.registered_tools.items():
            if only_tools_without_arguments and arguments_example != NO_ARGUMENTS:
                continue  # skip tools that need input
            line = f"- {tool_name}: use when {when_to_use}"
            if include_arguments and arguments_example != NO_ARGUMENTS:
                line += f". arguments: {arguments_example}"
            menu_lines.append(line)
        return "\n".join(menu_lines)
