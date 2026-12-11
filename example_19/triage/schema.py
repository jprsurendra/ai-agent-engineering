"""
schema.py: what a triaged support message looks like, as ONE Pydantic model.

The same model is used three ways:
    1. described in the prompt              (JSON prompting: the model reads the rules)
    2. sent as a JSON schema                (structured output: response_format)
    3. validating every reply, ALWAYS       (whatever the provider promised)

Why 3 even with structured output? A schema in the request is a request. Providers differ in
which keywords they enforce (enum, pattern, maxLength...), a model can be cut off by a token
limit, and the same code may later run against another provider. Pydantic is the one check
that is ours.
"""
import copy
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Category = Literal["order_status", "refund", "damaged_item", "payment", "account", "other"]
Priority = Literal["low", "normal", "high", "urgent"]


class TicketTriage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Category
    priority: Priority
    order_id: str | None = Field(None, pattern=r"^ORD-\d{6}$")
    summary: str = Field(min_length=3, max_length=120)


FIELD_RULES = """category: one of order_status, refund, damaged_item, payment, account, other
priority: one of low, normal, high, urgent. urgent = money taken twice or a safety problem;
          high = a damaged or wrong item, or a refund that is late; normal = most questions; low = no action needed
order_id: the order id exactly as ORD-xxxxxx (six digits), or null if the message has none.
          If the customer writes only the six digits, add ORD- in front.
summary:  one short English sentence, at most 120 characters"""


def strict_json_schema(model: type[BaseModel] = TicketTriage) -> dict:
    """Pydantic's schema, made fit for strict structured output:
        every object: "additionalProperties": false
        every property listed in "required" (an optional field stays nullable: anyOf [..., null])
        no "title" and no "default" keys (noise for the model, and some providers reject "default")"""
    def clean(node):
        if isinstance(node, dict):
            node = {k: clean(v) for k, v in node.items() if k not in ("title", "default")}
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            return node
        if isinstance(node, list):
            return [clean(item) for item in node]
        return node
    return clean(copy.deepcopy(model.model_json_schema()))


def response_format(model: type[BaseModel] = TicketTriage) -> dict:
    """The `response_format` field of a chat request (OpenAI format; Ollama's /v1 accepts it)."""
    return {"type": "json_schema",
            "json_schema": {"name": "ticket_triage", "strict": True, "schema": strict_json_schema(model)}}
