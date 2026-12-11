"""
extractors.py: two ways to turn a support message into a TicketTriage.

    JsonPromptTriage   (the way of examples 05-06)
        prompt: the field rules + "reply with JSON only"
        reply:  text that SHOULD contain JSON  ->  cut out the {...}  ->  Pydantic
    StructuredTriage   (NEW in example 19)
        prompt: the field rules (meaning: what "urgent" is, when order_id is null)
        request: response_format = the JSON schema (types, enums, required fields)
        reply:  JSON text  ->  Pydantic (always, see schema.py)

Both do the same thing when Pydantic says no: ONE repair attempt that sends the field errors
back (field names and the rule they broke, never a stack trace), then give up honestly.
TriageResult says what happened, so part 3 can count it: valid at once, valid after repair, failed.
"""
import json
from dataclasses import dataclass, field

from pydantic import ValidationError

from .schema import FIELD_RULES, TicketTriage, response_format

JSON_PROMPT = f"""You triage customer messages for the ShopEasy online shop.
Read the message and fill in these fields:
{FIELD_RULES}

Reply with ONE JSON object and nothing else, for example:
{{"category": "refund", "priority": "normal", "order_id": "ORD-100002", "summary": "Customer wants to return a bedsheet."}}"""

STRUCTURED_PROMPT = f"""You triage customer messages for the ShopEasy online shop.
Fill in the fields of the ticket_triage object:
{FIELD_RULES}"""


@dataclass
class TriageResult:
    triage: TicketTriage | None
    attempts: int                                       # LLM calls: 1, or 2 with a repair
    errors: list[str] = field(default_factory=list)     # why a reply was refused, one line per reply

    @property
    def outcome(self) -> str:
        return "failed" if self.triage is None else "valid" if self.attempts == 1 else "repaired"


def errors_of(reply_text: str) -> tuple[TicketTriage | None, str]:
    """Parse and validate one reply. Returns (triage, "") or (None, a short reason for the model)."""
    start, end = reply_text.find("{"), reply_text.rfind("}")
    if start < 0:
        return None, "the reply contained no JSON object"
    if end <= start:
        return None, "the JSON object was cut off (no closing brace)"     # e.g. a token limit
    try:
        data = json.loads(reply_text[start:end + 1])
    except ValueError:
        return None, "the reply was not valid JSON"
    try:
        return TicketTriage.model_validate(data), ""
    except ValidationError as error:
        parts = [f"{'.'.join(map(str, e['loc'])) or 'object'}: {e['msg']}" for e in error.errors()]
        return None, "; ".join(parts)


class _Triage:
    system_prompt = ""

    def __init__(self, llm_client, repair: bool = True):
        self.llm_client, self.repair = llm_client, repair

    def _request(self, messages: list[dict]):
        raise NotImplementedError

    def triage(self, message: str) -> TriageResult:
        messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": message}]
        result = TriageResult(None, 0)
        for _ in range(2 if self.repair else 1):
            reply = self._request(messages)
            result.attempts += 1
            triage, problem = errors_of(reply.content)
            if triage is not None:
                result.triage = triage
                return result
            result.errors.append(problem)
            messages += [{"role": "assistant", "content": reply.content},
                         {"role": "user", "content": f"That reply was refused: {problem}. "
                                                     "Send the corrected JSON object only."}]
        return result


class JsonPromptTriage(_Triage):
    system_prompt = JSON_PROMPT

    def _request(self, messages):
        return self.llm_client.chat(messages)


class StructuredTriage(_Triage):
    system_prompt = STRUCTURED_PROMPT

    def _request(self, messages):
        return self.llm_client.chat(messages, response_format=response_format())
