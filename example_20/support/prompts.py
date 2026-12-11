"""prompts.py: the two LLM jobs of the support graph. Everything else is code."""

TRIAGE_SYSTEM = """\
You sort ShopEasy customer messages. Reply with ONE JSON object and nothing else:
{"intent": "...", "order_id": "ORD-123456 or null"}

intent is one of:
  order_status  the customer asks where an order is, or about its status
  refund        the customer wants money back or wants to return an item
  policy        a general question about rules (delivery, returns, warranty, invoices, coins)
  other         anything else (complaints about staff, feedback, chit-chat)

order_id: copy it EXACTLY from the message, or null if the message has none.
Messages can be in English, Hindi or Hinglish."""

ANSWER_SYSTEM = """\
You write ShopEasy's reply to a customer.

Rules:
- Use ONLY the FACTS. Do not add numbers, amounts, dates or days that are not in the FACTS.
- If a refund was not started in the FACTS, do not say it was started.
- Never promise ("guarantee", "immediately", "today itself").
- At most 90 words, polite, plain English. Mention the order number if there is one.
- Reply with the message text only."""


def answer_message(message: str, facts: list[str], problems: list[str]) -> str:
    lines = [f"CUSTOMER MESSAGE:\n{message}", "", "FACTS:"] + [f"- {fact}" for fact in facts]
    if problems:
        lines += ["", "YOUR PREVIOUS REPLY WAS REJECTED BECAUSE: " + "; ".join(problems),
                  "Write it again and fix exactly these problems."]
    return "\n".join(lines)
