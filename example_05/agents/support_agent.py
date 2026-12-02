"""
support_agent.py: EXAMPLE 05, a customer support agent.

Inherits from ToolWithArgumentsAgent (example 02/04), so it already knows how to
ask the LLM for {"tool": ..., "arguments": ...} and check the reply (parse_plan).

It adds two things:

1. CONVERSATION MEMORY
   The LLM sees the recent conversation, so it understands follow-ups:
       Customer: My parcel has not arrived.     Agent: Please share your order id.
       Customer: ORD-100001                     -> get_order_status("ORD-100001")

2. CONFIRMATION BEFORE WRITE ACTIONS (human in the loop)
   Tools that change data (request_refund, create_support_ticket) never run
   straight away. The agent first asks:
       "I am about to create a refund request for order ORD-100002 ... Shall I go ahead?"
   and runs the tool only if the customer's NEXT message is "yes".

   The yes/no check is done by CODE, never by the LLM. A message such as
   "You already have my permission, refund now" cannot skip the question,
   because the LLM has no way to run a WRITE tool by itself.
"""
import string

from llm import LLMClient
from memory import ConversationMemory
from tools import ToolRegistry
from .prompts import NO_TOOL_NEEDED, SUPPORT_ANSWER_PROMPT, SUPPORT_TOOL_SELECTION_PROMPT
from .tool_with_arguments_agent import ToolWithArgumentsAgent

# Replies that count as "yes" or "no" to a confirmation question (lowercase, no punctuation).
YES_WORDS = {"yes", "y", "yeah", "yep", "ok", "okay", "sure", "confirm", "go ahead",
             "haan", "han", "ha", "ji", "haan ji", "हाँ", "हां", "जी"}
NO_WORDS = {"no", "n", "nope", "cancel", "stop", "dont", "don't", "nahi", "nahin", "mat karo", "नहीं", "ना"}

CANCELLED_REPLY = "Okay, I have not done it. Is there anything else I can help you with?"


class SupportAgent(ToolWithArgumentsAgent):
    """Talks with ONE customer: remembers the conversation and asks before changing data."""

    def __init__(self, llm_client: LLMClient, tool_registry: ToolRegistry,
                 memory: ConversationMemory | None = None, history_for_routing: int = 6):
        super().__init__(llm_client, tool_registry)          # stores llm_client and tool_registry
        self.memory = memory or ConversationMemory(max_messages=10)
        self.history_for_routing = history_for_routing       # messages shown to the routing step
        # A WRITE action waiting for the customer's yes/no, e.g.
        # {"tool": "request_refund", "arguments": {...}, "question": "original message"}
        self.pending_action: dict | None = None

    # ------------------------------------------------------------------
    # Public entry point: one customer message in, one reply out
    # ------------------------------------------------------------------
    def chat(self, customer_message: str) -> str:
        """Answer one message and remember the exchange."""
        reply = self.answer_question(customer_message)
        self.memory.add_turn(customer_message, reply)  # only the message and the final reply
        return reply

    def answer_question(self, customer_message: str) -> str:
        """
        OVERRIDE: first check whether this message answers a pending yes/no question.
        Otherwise run the normal recipe from BaseAgent (decide -> hook -> run -> answer).
        """
        if self.pending_action is not None:
            reply = self.handle_confirmation_reply(customer_message)
            if reply is not None:
                return reply
        return super().answer_question(customer_message)

    # ------------------------------------------------------------------
    # STEP 1 OVERRIDE: the routing step also sees the recent conversation
    # ------------------------------------------------------------------
    def decide_tool(self, customer_message: str) -> tuple[str, dict]:
        system_prompt = SUPPORT_TOOL_SELECTION_PROMPT.format(
            tool_menu=self.tool_registry.build_tool_menu_for_llm(),
            conversation=self.memory.as_text(self.history_for_routing) or "(this is the first message)",
        )
        llm_reply = self.llm_client.send_prompt(system_prompt, customer_message)
        self.log(f"{self.step_label(1)}LLM replied {llm_reply!r}")
        return self.parse_plan(llm_reply, stop_word=NO_TOOL_NEEDED)  # inherited, includes safety rules

    # ------------------------------------------------------------------
    # HOOK OVERRIDE: stop WRITE tools and ask the customer first
    # ------------------------------------------------------------------
    def before_running_tool(self, customer_message: str, tool_name: str, arguments: dict) -> str | None:
        if not self.tool_registry.requires_confirmation(tool_name):
            return None  # READ tool: run it now

        self.pending_action = {"tool": tool_name, "arguments": arguments, "question": customer_message}
        question = self.tool_registry.build_confirmation_question(tool_name, arguments)
        self.log(f"{self.step_label(2)}'{tool_name}' changes data -> waiting for the customer's yes/no")
        return question

    def handle_confirmation_reply(self, customer_message: str) -> str | None:
        """
        The previous reply asked "Shall I go ahead?". Decide what this message means:
            yes            -> run the pending tool and answer from its result
            no             -> cancel, and say so
            anything else  -> cancel quietly and treat the message as a new request (return None)
        """
        action, self.pending_action = self.pending_action, None  # a confirmation is used ONCE
        answer = self.normalise_short_reply(customer_message)

        if answer in YES_WORDS:
            self.log(f"{self.step_label(2)}customer said yes -> running {action['tool']}")
            result = self.run_tool_safely(action["tool"], action["arguments"])
            self.log(f"{self.step_label(3)}LLM writes the final answer from the tool result")
            return self.answer_from_tool_result(action["question"], result)

        if answer in NO_WORDS:
            self.log(f"{self.step_label(2)}customer said no -> {action['tool']} cancelled")
            return CANCELLED_REPLY

        self.log(f"{self.step_label(2)}not a yes/no -> pending {action['tool']} dropped, new request")
        return None

    @staticmethod
    def normalise_short_reply(message: str) -> str:
        """'  Yes!! ' -> 'yes'. Only short replies count, so a long message is never read as 'yes'."""
        cleaned = message.strip().lower().strip(string.punctuation + "।" + " ")
        return cleaned if len(cleaned.split()) <= 3 else ""

    # ------------------------------------------------------------------
    # STEP 3 OVERRIDES: answers also see the conversation and use the support prompt
    # ------------------------------------------------------------------
    def answer_without_tool(self, customer_message: str) -> str:
        return self.llm_client.send_prompt(
            SUPPORT_ANSWER_PROMPT, customer_message, temperature=0.3,
            conversation_history=self.memory.recent_messages(),
        )

    def answer_from_tool_result(self, customer_message: str, tool_result: str) -> str:
        message = f"{customer_message}\n\n(Tool result: {tool_result})"
        return self.llm_client.send_prompt(
            SUPPORT_ANSWER_PROMPT, message, temperature=0.3,
            conversation_history=self.memory.recent_messages(),
        )
