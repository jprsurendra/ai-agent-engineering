"""
fake_model.py: a scripted model for the tests and for `main.py --offline` (no Ollama needed).

triage  sorts by keywords (like a small model would), answers JSON
answer  repeats the FACTS in a polite sentence or two

Options to make it misbehave, so the graph's checks can be tested:
    bad_answers=N     the first N answers invent "Rs 500 compensation" and "guarantee"
    triage_text=True  triage answers in prose, not JSON (the graph falls back to rules)
    invent_order=True triage returns an order id the customer never wrote
    down=True         every call raises ConnectionError
"""
import json
import re

ORDER = re.compile(r"ORD-\d{6}")


class ScriptedModel:
    def __init__(self, bad_answers: int = 0, triage_text: bool = False, invent_order: bool = False,
                 down: bool = False):
        self.bad_answers = bad_answers
        self.triage_text = triage_text
        self.invent_order = invent_order
        self.down = down
        self.calls: list[str] = []            # "triage" / "answer"
        self.answer_prompts: list[str] = []

    def send_prompt(self, system_prompt: str, user_message: str, temperature: float = 0.0,
                    conversation_history=None) -> str:
        kind = "triage" if system_prompt.startswith("You sort") else "answer"
        self.calls.append(kind)
        if self.down:
            raise ConnectionError("model is down")
        return self._triage(user_message) if kind == "triage" else self._answer(user_message)

    def _triage(self, message: str) -> str:
        if self.triage_text:
            return "Sure! This looks like a refund request to me."
        text = message.lower()
        order = ORDER.search(message)
        if any(word in text for word in ("rude", "complain", "staff", "hello")):
            intent = "other"
        elif not order and text.startswith(("how", "what", "can i", "do you", "is there")):
            intent = "policy"
        elif any(word in text for word in ("refund", "return", "money back", "wapas")):
            intent = "refund"
        elif order or any(word in text for word in ("where", "status", "track")):
            intent = "order_status"
        elif any(word in text for word in ("policy", "how", "can i", "warranty", "gstin", "coins", "delivery")):
            intent = "policy"
        else:
            intent = "other"
        order_id = "ORD-999999" if self.invent_order else (order.group(0) if order else None)
        return json.dumps({"intent": intent, "order_id": order_id})

    def _answer(self, prompt: str) -> str:
        self.answer_prompts.append(prompt)
        facts = [line[2:] for line in prompt.split("FACTS:\n", 1)[1].splitlines() if line.startswith("- ")]
        facts = [fact for fact in facts if not fact.startswith("YOUR PREVIOUS")]
        own = [fact for fact in facts if not fact.startswith("[")]
        policy = [fact.split("] ", 1)[1] for fact in facts if fact.startswith("[")]
        text = " ".join(["Thank you for contacting ShopEasy."] + own[:3] + policy[:1])
        if self.bad_answers > 0:
            self.bad_answers -= 1
            text += " We guarantee an extra Rs 500 compensation."
        return text
