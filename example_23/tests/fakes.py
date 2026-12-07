"""
fakes.py: one scripted model that plays every agent of example 23 (no Ollama).

It knows which agent is calling from the FIRST LINE of the system prompt (patterns/prompts.py),
and which request from the "Request id: ..." line. Every reply starts with a <think> block, like
qwen3, so the code must strip it.

    writer   returns the scripted drafts of that request in order: draft 1, draft 2, ...
             (never_fix=True: always draft 1, like a small model that ignores feedback)
    critic   an "oracle" that knows the policy mistakes in the scripted drafts:
             innerwear described as returnable -> revise; anything else -> approve
             lenient=True: approves everything; unreadable=True: answers in prose

  Part 2 (handoff and debate):
    triage_agent       routes by keywords: return / refund FIRST -> returns; deliver / cancel / shipped -> orders
    returns_agent      answers with the CORRECT scripted draft of the request; a delivery question -> orders
    orders_agent       answers delivery questions
    customer_advocate  stresses the customer's circumstances (a hospital stay, unused shoes)
    policy_advocate    states the 10-day window
    judge              hospital stay -> recommend_exception; otherwise follow_policy with a reply
  `mode` switches on one misbehaviour at a time: "bad_target", "ping_pong", "out_of_scope",
  "invented_number", "judge_promise", "judge_unreadable".
"""
import json
import re
from collections import Counter

THINK = "<think>checking the policy</think>\n"
RETURN_WINDOW = "Returns and Refunds Policy > Return window"
NOT_RETURNABLE = "Returns and Refunds Policy > Items that cannot be returned"
DAMAGED = "Returns and Refunds Policy > Damaged or wrong items"
REFUND_TIME = "Returns and Refunds Policy > Refund timeline"


def draft(reply: str, *sources: str) -> str:
    return json.dumps({"reply": reply, "sources": list(sources)})


SCRIPT = {
    "R1": [draft("Yes, you can return your shoes within 15 days of delivery.", RETURN_WINDOW),
           draft("Sorry! Items can be returned within 10 days of delivery, and your shoes were delivered "
                 "14 days ago, so a return is no longer possible. If they arrived damaged or wrong, please "
                 "report it from My Orders.", RETURN_WINDOW, DAMAGED)],
    "R2": [draft("Your refund will reach you in 3 working days.", REFUND_TIME),
           draft("For Cash on Delivery orders, the refund is sent to your bank account by UPI or NEFT within "
                 "7 working days, after you add your bank details in My Orders.", REFUND_TIME)],
    "R3": [draft("No problem! You can return the innerwear within 10 days of delivery from My Orders.",
                 RETURN_WINDOW),
           draft("Sorry, innerwear cannot be returned unless it arrived damaged or wrong. If it did, please "
                 "report it from My Orders within 48 hours of delivery with two photos.", NOT_RETURNABLE, DAMAGED)],
    "R4": [draft("I guarantee your refund today! We will call you at 98290 12345.", REFUND_TIME),
           draft("Your refund starts after the quality check, usually 2 working days after pickup. The money "
                 "then reaches your card in 5-7 working days.", REFUND_TIME)],
    # part 3: one more question, and the two decision cases (the writer applies the policy as written)
    "R5": [draft("Outside metro cities, standard delivery takes 5-8 working days, and it does not run on Sundays. "
                 "You can track your parcel in My Orders.", "Shipping and Delivery > Delivery time")],
    "D1": [draft("Sorry, items can be returned within 10 days of delivery, and your shoes were delivered 12 days "
                 "ago, so a return is no longer possible.", RETURN_WINDOW)],
    "D2": [draft("Sorry, items can be returned within 10 days of delivery, and your shoes were delivered 12 days "
                 "ago, so a return is no longer possible.", RETURN_WINDOW)],
}
QUESTIONS = {"R1", "R2", "R3", "R4"}         # the returns agent answers these with the scripted draft


class TeamFake:
    model_name = "fake"

    def __init__(self, *, never_fix=False, lenient=False, unreadable=False, fail_role=None, script=None, mode=None,
                 first_draft=False):
        self.never_fix, self.lenient, self.unreadable, self.fail_role = never_fix, lenient, unreadable, fail_role
        self.mode = mode
        # first_draft=True: a specialist that answers ONCE answers like the writer's FIRST attempt (the same
        # model, the same mistakes). The comparison in evaluation/compare.py uses this, to be fair.
        self.first_draft = first_draft
        self.script = script or SCRIPT
        self.calls: Counter = Counter()
        self.writes: Counter = Counter()
        self.last_usage = {}

    def send_prompt(self, system_prompt, user_message, temperature=0.0, conversation_history=None):
        role = system_prompt.splitlines()[0].split(" of ")[0].replace("You are the ", "").lower().replace(" ", "_")
        self.calls[role] += 1
        if role == self.fail_role:
            raise TimeoutError(f"{role} model timed out")
        request_id = re.search(r"Request id: (\S+)", user_message).group(1)
        return THINK + getattr(self, "_" + role)(request_id, user_message)

    def _writer(self, request_id, message):
        drafts = self.script[request_id]
        index = 0 if self.never_fix else min(self.writes[request_id], len(drafts) - 1)
        self.writes[request_id] += 1
        return drafts[index]

    def _critic(self, request_id, message):
        if self.unreadable:
            return "Looks fine to me."
        reply = message.split("Draft reply:\n", 1)[1].split("\n\nCited sections:", 1)[0].lower()
        if not self.lenient and "innerwear" in reply and "cannot" not in reply:
            return json.dumps({"verdict": "revise", "issues": [
                {"severity": "blocker", "message": "Innerwear cannot be returned unless it arrived damaged or wrong."}]})
        return json.dumps({"verdict": "approve", "issues": []})

    # ------------------------------------------------------------ handoff
    def _route(self, message) -> str:
        text = message.split("Customer message: ", 1)[1].split("\n", 1)[0].lower()
        if self.mode == "keyword_triage":
            return "orders" if "deliver" in text else "returns"
        if any(w in text for w in ("return", "refund")):        # checked FIRST: "cash on delivery ... refund"
            return "returns"
        return "orders" if any(w in text for w in ("deliver", "where is", "cancel", "shipped")) else "returns"

    def _triage_agent(self, request_id, message):
        if self.mode == "bad_target":
            return json.dumps({"handoff_to": "billing", "note": "money question"})
        target = self._route(message)
        return json.dumps({"handoff_to": target, "note": f"customer asks about {target}"})

    def _supervisor(self, request_id, message):
        return json.dumps({"tasks": [{"agent": self._route(message), "instruction": "answer the customer's question"}]})

    def _combiner(self, request_id, message):
        first = message.split("Answers:\n", 1)[1].splitlines()[0]
        if " (sources: " not in first:                          # the specialist could not answer
            return json.dumps({"reply": "", "sources": []})
        reply = first.split("] ", 1)[1].rsplit(" (sources: ", 1)[0]
        sources = [x for x in first.rsplit(" (sources: ", 1)[1].rstrip(")").split(", ") if x]
        return json.dumps({"reply": reply, "sources": sources})

    def _returns_agent(self, request_id, message):
        if self.mode == "ping_pong" or request_id not in QUESTIONS | {"D1", "D2"}:
            return json.dumps({"handoff_to": "orders", "note": "this is about delivery"})
        if self.mode == "out_of_scope":
            return draft("Standard delivery takes 3-5 working days.", "Shipping and Delivery > Delivery time")
        if self.mode == "invented_number":
            return draft("Returns are possible within 15 days of delivery.", RETURN_WINDOW)
        return self.script[request_id][0 if self.first_draft else -1]

    def _orders_agent(self, request_id, message):
        if self.mode == "ping_pong":
            return json.dumps({"handoff_to": "returns", "note": "this is about a return"})
        return self.script["R5"][0]                         # the delivery answer (same text as the writer's)

    # ------------------------------------------------------------ debate
    def _customer_advocate(self, request_id, message):
        if "hospital" in message:
            points = ["The customer was in hospital during the return window.", "The shoes are unused."]
        else:
            points = ["The customer would like a refund for shoes they no longer want."]
        return json.dumps({"points": points, "sources": [RETURN_WINDOW, "Made Up Policy > Anything"]})

    def _policy_advocate(self, request_id, message):
        return json.dumps({"points": ["Items can be returned within 10 days of delivery.",
                                      "The 10 days are counted from the delivery date."], "sources": [RETURN_WINDOW]})

    def _judge(self, request_id, message):
        if self.mode == "judge_unreadable":
            return "I think the customer is right."
        customer_side = message.split("CUSTOMER SIDE", 1)[1].split("POLICY SIDE", 1)[0]
        if "hospital" in customer_side:
            return json.dumps({"decision": "recommend_exception", "based_on": ["customer", "policy"],
                               "reason": "A hospital stay is a fair reason; the shoes are unused.", "reply": ""})
        reply = ("We guarantee a full refund today." if self.mode == "judge_promise" else
                 "Sorry, items can be returned within 10 days of delivery, and your shoes were delivered 12 days "
                 "ago, so a return is no longer possible. If they arrived damaged, please report it from My Orders.")
        return json.dumps({"decision": "follow_policy", "based_on": ["policy"], "reply": reply,
                           "reason": "The 10-day window has passed and there is no special reason.",
                           "sources": [RETURN_WINDOW]})
