"""
tools.py: the support-desk tools (ordinary Python functions, nothing AI about them).

HOW TO ADD A NEW TOOL:
    1. Write a normal function with named parameters.
    2. Put @agent_tool(...) above it.
    3. If the tool CHANGES data, add confirmation_message="..." so the agent
       asks the customer before running it.

READ tools  : get_order_status, check_refund_eligibility
WRITE tools : request_refund, create_support_ticket   (need the customer's "yes")
"""
import re
from datetime import date, timedelta

from .order_database import ORDERS, REFUND_REQUESTS, RETURN_WINDOW_DAYS, SUPPORT_TICKETS

# Filled automatically by the @agent_tool decorator below.
AVAILABLE_TOOLS = []

ORDER_ID_PATTERN = re.compile(r"^ORD-\d{6}$")
TICKET_PRIORITIES = ("low", "normal", "high")


def agent_tool(when_to_use: str, arguments_example: str = "{}", confirmation_message: str | None = None):
    """
    Decorator that marks a function as a tool for the agent.

    when_to_use          : tells the LLM WHEN to choose this tool
    arguments_example    : the JSON the LLM must send ("{}" = no input)
    confirmation_message : only for WRITE tools. A sentence with {placeholders}
                           for the arguments, e.g. "open a ticket: {summary}".
                           If set, the agent asks "Shall I go ahead?" first.
    """
    def add_to_available_tools(tool_function):
        AVAILABLE_TOOLS.append(
            {
                "tool_name": tool_function.__name__,
                "tool_function": tool_function,
                "when_to_use": when_to_use,
                "arguments_example": arguments_example,
                "confirmation_message": confirmation_message,
            }
        )
        return tool_function

    return add_to_available_tools


def clean_order_id(order_id: str) -> str:
    """
    Normalise and check an order id: " ord-100002 " -> "ORD-100002".
    Raises ValueError with a clear message, so the LLM (and the customer) can fix it.
    """
    order_id = str(order_id).strip().upper()
    if not ORDER_ID_PATTERN.match(order_id):
        raise ValueError("order_id must look like ORD-100001")
    return order_id


def refund_status_of(order: dict) -> tuple[bool, str]:
    """
    The refund RULE, written once and used by two tools.
    Returns (allowed, explanation).
    """
    if order["status"] == "cancelled":
        return False, "the order was cancelled, so nothing was charged"
    if order["status"] != "delivered":
        return False, "the order has not been delivered yet"
    last_day = order["delivered_on"] + timedelta(days=RETURN_WINDOW_DAYS)
    if last_day < date.today():
        return False, f"the return window closed on {last_day:%d %b %Y}"
    return True, f"a refund can be requested until {last_day:%d %b %Y}"


# =========================================================================================
#                READ tools: they only look things up
# =========================================================================================
@agent_tool(
    "the customer asks where their order is, its status or its delivery date",
    '{"order_id": "ORD-xxxxxx"}',
)
def get_order_status(order_id: str) -> str:
    order_id = clean_order_id(order_id)
    order = ORDERS.get(order_id)
    if order is None:
        return f"{order_id}: no such order"
    text = f"{order_id} ({order['product']}): {order['status']}"
    if order["expected_delivery"]:
        text += f", expected delivery on {order['expected_delivery']:%d %b %Y}"
    if order["delivered_on"]:
        text += f", delivered on {order['delivered_on']:%d %b %Y}"
    return text


@agent_tool(
    "the customer asks IF they can return an order or get their money back. "
    "Do NOT use for general refund policy questions",
    '{"order_id": "ORD-xxxxxx"}',
)
def check_refund_eligibility(order_id: str) -> str:
    order_id = clean_order_id(order_id)
    order = ORDERS.get(order_id)
    if order is None:
        return f"{order_id}: no such order"
    allowed, explanation = refund_status_of(order)
    return f"{order_id}: refund {'allowed' if allowed else 'NOT allowed'}, {explanation}"


# =========================================================================================
#                WRITE tools: they change data, so they need confirmation
# =========================================================================================
@agent_tool(
    "the customer clearly asks to START a refund or return for a specific order",
    '{"order_id": "ORD-xxxxxx", "reason": "<short reason in the customer\'s words>"}',
    confirmation_message="create a refund request for order {order_id} (reason: {reason})",
)
def request_refund(order_id: str, reason: str) -> str:
    order_id = clean_order_id(order_id)
    order = ORDERS.get(order_id)
    if order is None:
        return f"{order_id}: no such order"

    # The RULE is checked here, in code, again. The LLM may have skipped
    # check_refund_eligibility, or a customer may have talked it into "approving".
    allowed, explanation = refund_status_of(order)
    if not allowed:
        return f"Refund NOT created for {order_id}: {explanation}"

    # Idempotent: asking twice must not create two refunds.
    if order_id in REFUND_REQUESTS:
        existing = REFUND_REQUESTS[order_id]
        return f"A refund request {existing['refund_id']} already exists for {order_id}"

    refund_id = f"RF-{5001 + len(REFUND_REQUESTS)}"
    REFUND_REQUESTS[order_id] = {"refund_id": refund_id, "reason": str(reason)[:200], "amount": order["amount"]}
    return (f"Refund request {refund_id} created for {order_id} (Rs. {order['amount']}). "
            "The money will reach the original payment method in 5-7 working days")


@agent_tool(
    "the customer is upset, wants to complain, or asks to talk to a human",
    '{"summary": "<one line about the problem>", "priority": "low | normal | high"}',
    confirmation_message="open a support ticket with {priority} priority: \"{summary}\"",
)
def create_support_ticket(summary: str, priority: str = "normal") -> str:
    priority = str(priority).strip().lower()
    if priority not in TICKET_PRIORITIES:
        raise ValueError(f"priority must be one of {', '.join(TICKET_PRIORITIES)}")
    summary = str(summary).strip()[:200]
    if len(summary) < 5:
        raise ValueError("summary must describe the problem in a few words")

    ticket_id = f"SUP-{1001 + len(SUPPORT_TICKETS)}"
    SUPPORT_TICKETS.append({"ticket_id": ticket_id, "summary": summary, "priority": priority})
    reply_time = "4 hours" if priority == "high" else "24 hours"
    return f"Ticket {ticket_id} created ({priority} priority). A support person will contact you within {reply_time}"
