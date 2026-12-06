"""
memory_fakes.py: a fake LLM for example 17 that plays THREE roles, like the real model does:

    the agent        (system prompt from agent/prompts.py)      -> tool call / answer, like ShopFake
    the extractor    (system prompt "You keep the long-term ...") -> JSON facts from simple rules
    the summarizer   (system prompt "Update the running summary") -> a short summary

It writes down every prompt it gets, so tests can check WHAT the model saw
(for example: no email address ever reaches the extractor).
"""
import json
import re

from resilience import ResilientLLMClient, RetryPolicy


class MemoryFake:
    model_name = "fake"

    def __init__(self, fail_extractor: bool = False):
        self.fail_extractor = fail_extractor
        self.last_usage = {}
        self.agent_prompts: list[str] = []
        self.extractor_messages: list[str] = []
        self.summary_messages: list[str] = []

    def send_prompt(self, system_prompt, user_message, temperature=0.0, conversation_history=None):
        self.last_usage = {"prompt_tokens": 50, "completion_tokens": 10}
        if system_prompt.startswith("You keep the long-term memory"):
            self.extractor_messages.append(user_message)
            if self.fail_extractor:
                raise RuntimeError("extractor model down")
            return self._extract(user_message)
        if system_prompt.startswith("Update the running summary"):
            self.summary_messages.append(user_message)
            ids = sorted(set(re.findall(r"ORD-\d{6}", user_message)))
            return f"<think>short</think>The customer asked about {', '.join(ids) or 'shop questions'}."
        return self._agent(system_prompt, user_message, conversation_history or [])

    def _agent(self, system_prompt, user_message, history):
        self.agent_prompts.append(system_prompt)
        hindi = "prefers replies in Hindi" in system_prompt
        if user_message.startswith("Tool result of get_order_status: "):
            text = user_message.split(": ", 1)[1]
            return json.dumps({"answer": ("[hi] " if hindi else "") + text})
        everything = " ".join(m["content"] for m in history) + " " + user_message
        order_ids = re.findall(r"ORD-\d{6}", everything)
        if order_ids:
            return json.dumps({"tool": "get_order_status", "arguments": {"order_id": order_ids[-1]}})
        return json.dumps({"answer": ("[hi] " if hindi else "") + "Noted. How can I help with your orders?"})

    @staticmethod
    def _extract(message: str) -> str:
        known = {int(i): text for i, text in re.findall(r"#(\d+): (.+)", message)}
        customer = re.search(r"Customer: (.*)", message).group(1)
        lower = customer.lower()
        city_id = next((i for i, text in known.items() if "lives in" in text), None)
        facts, forget = [], []
        if "reply in hindi" in lower:
            facts.append({"text": "The customer prefers replies in Hindi.", "category": "preference", "replaces": None})
        city = re.search(r"\b(?:live in|moved to) ([A-Z][a-z]+)", customer)
        if city and "forget" not in lower:
            facts.append({"text": f"The customer lives in {city.group(1)}.", "category": "identity",
                          "replaces": city_id})
        if "forget that i live" in lower and city_id:
            forget.append(city_id)
        if "email" in lower:                     # a careless model: tries to store whatever it got
            facts.append({"text": f"The customer said: {customer[:80]}", "category": "identity", "replaces": None})
        if "my order" in lower and "?" in customer:   # a careless model: tries to store a question
            facts.append({"text": "Where is my order?", "category": "context", "replaces": None})
        return json.dumps({"facts": facts, "forget": forget})


def resilient(model) -> ResilientLLMClient:
    return ResilientLLMClient(model, retry_policy=RetryPolicy(max_attempts=1), sleep=lambda s: None)
