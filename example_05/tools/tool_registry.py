"""
tool_registry.py: the list of things the agent is allowed to do.

For each tool we store:
    - the Python function to run
    - WHEN to use it            (the LLM reads this to CHOOSE the tool)
    - an ARGUMENTS example      (the LLM reads this to FILL IN the values)
    - a CONFIRMATION message    (NEW in example 05, only for tools that change data)

READ tools vs WRITE tools:
    READ  tools only look things up (order status, refund rules). Safe to run any time.
    WRITE tools change something (create a refund, open a ticket). They need the
          customer's "yes" first. A tool is a WRITE tool when it has a
          confirmation_message.
"""

NO_ARGUMENTS = "{}"  # the arguments example of a tool that needs no input


class ToolRegistry:
    """Keeps tools by name, builds the menu for the LLM, and runs a chosen tool."""

    def __init__(self, *tool_definitions: dict):
        """
        Each tool definition is a dict:
            {"tool_name": ..., "tool_function": ..., "when_to_use": ...,
             "arguments_example": ..., "confirmation_message": ...}
        Example: ToolRegistry(*AVAILABLE_TOOLS)
        """
        # tool name -> {"function", "when_to_use", "arguments_example", "confirmation_message"}
        self.registered_tools: dict[str, dict] = {}
        for tool_definition in tool_definitions:
            self.register_tool(**tool_definition)

    def register_tool(self, tool_name: str, tool_function, when_to_use: str,
                      arguments_example: str = NO_ARGUMENTS, confirmation_message: str | None = None):
        """Add a new tool. Two tools with the same name would overwrite each other, so we stop that."""
        if tool_name in self.registered_tools:
            raise ValueError(f"Tool '{tool_name}' is already registered")
        self.registered_tools[tool_name] = {
            "function": tool_function,
            "when_to_use": when_to_use,
            "arguments_example": arguments_example,
            "confirmation_message": confirmation_message,
        }

    def is_registered(self, tool_name: str) -> bool:
        """True if a tool with this exact name exists."""
        return tool_name in self.registered_tools

    def requires_confirmation(self, tool_name: str) -> bool:
        """True for WRITE tools: they must not run before the customer says yes."""
        return self.registered_tools[tool_name]["confirmation_message"] is not None

    def build_confirmation_question(self, tool_name: str, arguments: dict) -> str:
        """
        Turn the tool's confirmation template into a question for the customer:
            template : "create a refund request for order {order_id} (reason: {reason})"
            result   : "I am about to create a refund request for order ORD-100002
                        (reason: arrived damaged). Shall I go ahead? Please reply yes or no."

        Written by CODE, not by the LLM, so the customer always sees exactly
        what will happen, with the real values.
        """
        template = self.registered_tools[tool_name]["confirmation_message"]
        try:
            action = template.format(**arguments)
        except (KeyError, IndexError):
            # The LLM left out a value the template needs: show the raw request instead.
            action = f"run {tool_name} with {arguments}"
        return f"I am about to {action}. Shall I go ahead? Please reply yes or no."

    def execute_tool(self, tool_name: str, arguments: dict | None = None) -> str:
        """
        Run the tool. **arguments unpacks a dict into named parameters:
            {"order_id": "ORD-100001"}  ->  get_order_status(order_id="ORD-100001")
        """
        return self.registered_tools[tool_name]["function"](**(arguments or {}))

    def build_tool_menu_for_llm(self) -> str:
        """
        Turn the registry into text the LLM can read, for example:
            - get_order_status: use when ... arguments: {"order_id": "ORD-xxxxxx"}
        """
        menu_lines = []
        for tool_name, tool in self.registered_tools.items():
            line = f"- {tool_name}: use when {tool['when_to_use']}"
            if tool["arguments_example"] != NO_ARGUMENTS:
                line += f". arguments: {tool['arguments_example']}"
            menu_lines.append(line)
        return "\n".join(menu_lines)
