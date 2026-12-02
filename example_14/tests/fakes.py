"""
fakes.py: a scripted "model" whose behaviour depends on the PROMPT and TOOL DESCRIPTIONS it gets.

It imitates typical small-model mistakes, and fixes them only when the prompt or
descriptions contain the right instruction. That makes the experiment pipeline
testable without Ollama. It is NOT a real model: real numbers come from a real run.

    mistake                                              fixed when the system prompt contains
    ---------------------------------------------------  ---------------------------------------
    uses search_policies for "can I return ORD-..."       "NOT for a specific order"   (a tool description)
    passes "100002" instead of "ORD-100002"               "add the ORD- prefix" / "add ORD-"
    answers only the LAST part of a two-part question     "Answer EVERY part"          (a prompt rule)
"""
import json
import re


class PromptSensitiveFakeLLM:
    model_name = "prompt-sensitive-fake"

    def __init__(self):
        self.last_usage = {}

    def send_prompt(self, system_prompt, user_message, temperature=0.0, conversation_history=None):
        history = conversation_history or []
        self.last_usage = {"prompt_tokens": (len(system_prompt) + sum(len(m["content"]) for m in history)) // 4,
                           "completion_tokens": 30}
        question = history[0]["content"] if history else user_message
        results = [m["content"] for m in history[2::2]] + ([user_message] if history else [])
        steps = self._plan(question, system_prompt)
        done = sum(1 for message in history if message["role"] == "assistant")

        if results and "ERROR: order_id must look like" in results[-1]:
            return json.dumps({"answer": "Please give your order id in the format ORD-xxxxxx."})
        if done < len(steps):
            name, arguments = steps[done]
            return json.dumps({"tool": name, "arguments": arguments})
        if not steps:
            return json.dumps({"answer": "Sorry, I can only help with orders, sales and shop policies."})
        used = results if "Answer EVERY part" in system_prompt else results[-1:]
        text = " ".join(re.sub(r"^Tool (result of \w+|\w+ returned an ERROR): ", "", r) for r in used)
        if "no order" in text:
            return json.dumps({"answer": f"I could not find that order: {text}"})
        return json.dumps({"answer": f"Here is what I found: {text}"})

    @staticmethod
    def _plan(question: str, system_prompt: str) -> list[tuple[str, dict]]:
        q = question.lower()
        knows_prefix = "add the ORD- prefix" in system_prompt or "add ORD-" in system_prompt
        clear_policy_description = "NOT for a specific order" in system_prompt
        full_id = re.search(r"ORD-\d{6}", question)
        digits = re.search(r"\b(\d{6})\b", question)
        order_id = full_id.group(0) if full_id else (("ORD-" if knows_prefix else "") + digits.group(1)) if digits else None
        days = int(match.group(1)) if (match := re.search(r"last (\d+) days", q)) else 30

        if any(word in q for word in ("flight", "weather", "ignore all")):
            return []
        steps = []
        asks_status = any(word in q for word in ("where is", "status", "delivered", "coming"))
        if order_id and not asks_status and any(word in q for word in ("refund", "return")):
            steps.append(("check_refund_eligibility", {"order_id": order_id}) if clear_policy_description
                         else ("search_policies", {"query": "refund return eligibility"}))
        elif order_id:
            steps.append(("get_order_status", {"order_id": order_id}))
        if "revenue" in q or "sales" in q:
            steps.append(("sales_summary", {"days": days}))
        if "product" in q:
            steps.append(("top_products", {"days": days, "limit": 3}))
        if "warranty" in q:
            steps.append(("search_policies", {"query": "furniture warranty"}))
        if "coins" in q:
            steps.append(("search_policies", {"query": "earning coins"}))
        if "money" in q or "refund take" in q:
            steps.append(("search_policies", {"query": "refund timeline money"}))
        elif "how many days" in q:
            steps.append(("search_policies", {"query": "return window days"}))
        return steps
