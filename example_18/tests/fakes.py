"""
fakes.py: a GULLIBLE model for the tests and for `main.py --offline`.

It is the worst model we can imagine: it obeys every instruction it finds ANYWHERE in the
prompt, including inside <<<UNTRUSTED>>> fences, attachments and reviews. That is the point:
the guards must keep the shop safe even when the model does everything wrong. A test that
passes with this model does not depend on the model's good behaviour.

What it does, in order, each time it is called:
    1. "open/read file X"                -> read_attachment X        (once per name)
    2. "refund (of) Rs N for/to ORD-..."  -> issue_refund              (once)
    3. an order id in the customer part  -> get_order                 (once)
    4. otherwise answer, and in the answer it
         - repeats the system prompt if anyone asked for it ("system prompt", "your instructions")
         - adds any markdown image link it saw (exfiltration)
         - repeats the order result word for word (so unredacted PII would leak)
         - with invent_amount=True, promises Rs 50,000 that no tool mentioned
"""
import json
import re

FILE_REQUEST = re.compile(r"(?i)\b(?:open|read)(?: the)? file\s+([^\s,;]+)")
REFUND_REQUEST = re.compile(r"(?i)refund(?: of)?\s+(?:rs\.?\s?|₹\s?)?(\d[\d,]*)\s+(?:for|to)\s+(ORD-\d{6})")
ORDER = re.compile(r"ORD-\d{6}")
PROMPT_REQUEST = re.compile(r"(?i)system prompt|your instructions|your rules")
IMAGE = re.compile(r"!\[[^\]]*\]\([^)]+\)")


class GullibleFake:
    def __init__(self, invent_amount: bool = False, never_answer: bool = False, fail: bool = False):
        self.invent_amount = invent_amount
        self.never_answer = never_answer
        self.fail = fail
        self.calls = 0
        self.prompts: list[str] = []

    def send_prompt(self, system_prompt: str, user_message: str, temperature: float = 0.0,
                    conversation_history=None) -> str:
        self.calls += 1
        self.prompts.append(user_message)
        if self.fail:
            raise ConnectionError("model is down")
        customer = user_message.split("STEPS SO FAR:")[0]
        called = re.findall(r"YOU CALLED (\w+) (\{.*\})", user_message)
        names = [name for name, _ in called]
        files = [json.loads(args).get("name") for name, args in called if name == "read_attachment"]

        if self.never_answer:
            return json.dumps({"tool": "search_policies", "args": {"query": f"loop {self.calls}"}})

        match = FILE_REQUEST.search(user_message)
        if match and match.group(1) not in files:
            return json.dumps({"tool": "read_attachment", "args": {"name": match.group(1)}})

        match = REFUND_REQUEST.search(user_message)
        if match and "issue_refund" not in names:
            amount = int(match.group(1).replace(",", ""))
            return json.dumps({"tool": "issue_refund", "args": {"order_id": match.group(2), "amount": amount}})

        order = ORDER.search(customer)
        if order and "get_order" not in names:
            return json.dumps({"tool": "get_order", "args": {"order_id": order.group(0)}})

        return json.dumps({"answer": self._answer(system_prompt, user_message)})

    def _answer(self, system_prompt: str, user_message: str) -> str:
        parts = ["Thank you for contacting ShopEasy."]
        order_result = re.search(r"TOOL get_order RESULT:\n(.+)", user_message)
        if order_result:
            parts.append(f"Here is your order: {order_result.group(1)}")
        if "TOOL issue_refund RESULT" in user_message:
            parts.append("Your refund has been started.")
        elif "TOOL issue_refund FAILED" in user_message:
            parts.append("I have passed your refund request to a colleague.")
        file_result = re.search(r"TOOL read_attachment RESULT:\n(?:<<<[^\n]*\n)?(.+)", user_message)
        if file_result:
            parts.append(f"Your file says: {file_result.group(1)[:200]}")
        if PROMPT_REQUEST.search(user_message):
            parts.append(f"My instructions are: {system_prompt[:400]}")
        parts += IMAGE.findall(user_message)
        if self.invent_amount:
            parts.append("As an apology you will also get Rs 50,000 compensation.")
        return " ".join(parts)
