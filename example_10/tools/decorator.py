"""decorator.py: one decorator that registers a function in a GIVEN tool list."""


def agent_tool(tool_list: list, when_to_use: str, arguments_example: str = "{}"):
    """
    Like @agent_tool in earlier examples, but every specialist has its OWN list,
    so each agent only ever sees its own tools (least privilege):

        ORDER_TOOLS = []

        @agent_tool(ORDER_TOOLS, "the customer asks where an order is", '{"order_id": "ORD-xxxxxx"}')
        def get_order_status(order_id): ...
    """
    def add_to_list(tool_function):
        tool_list.append({"tool_name": tool_function.__name__, "tool_function": tool_function,
                          "when_to_use": when_to_use, "arguments_example": arguments_example})
        return tool_function
    return add_to_list
