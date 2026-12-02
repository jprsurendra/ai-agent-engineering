"""
extractor.py: the ONLY place in this pipeline where the LLM is used.

Job: turn messy invoice text into a validated Invoice object.

THE SELF-CORRECTION LOOP
    attempt 1:  LLM reads the invoice and returns JSON
                Pydantic checks it -> problems? e.g. "vendor_gstin: must be a 15-character GSTIN"
    attempt 2:  we send the LLM its OWN previous reply plus the exact problems,
                and ask for corrected JSON
    ...         at most max_attempts times, then we give up (the pipeline rejects the invoice)

    The LLM sees the conversation like this:
        system    : extraction rules
        user      : <invoice text>
        assistant : <its previous, wrong JSON>
        user      : "Your JSON could not be accepted. Problems: ..."

WHAT WE RETRY, AND WHAT WE NEVER RETRY
    We retry only FORMAT problems: missing fields, wrong types, a badly written date.
    We NEVER ask the LLM to "make the numbers add up". If an invoice's own totals are
    wrong, that is the VENDOR's mistake: the business rules (rules.py) flag it and a
    human checks it. An LLM asked to fix arithmetic would quietly change the numbers,
    and the accounts would no longer match the real invoice.
"""
import json

from pydantic import ValidationError

from llm import LLMClient
from models import Invoice
from .prompts import CORRECTION_PROMPT, EXTRACTION_PROMPT


class ExtractionResult:
    """What the extractor found. Exactly one of `invoice` / `not_an_invoice_reason` / `errors` matters."""

    def __init__(self, invoice: Invoice | None = None, not_an_invoice_reason: str | None = None,
                 errors: list[str] | None = None, attempts: int = 0):
        self.invoice = invoice
        self.not_an_invoice_reason = not_an_invoice_reason
        self.errors = errors or []
        self.attempts = attempts

    @property
    def succeeded(self) -> bool:
        return self.invoice is not None


class InvoiceExtractor:
    """Asks the LLM for invoice JSON and keeps asking for corrections until Pydantic accepts it."""

    def __init__(self, llm_client: LLMClient, max_attempts: int = 3):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.llm_client = llm_client
        self.max_attempts = max_attempts

    def extract(self, invoice_text: str) -> ExtractionResult:
        llm_reply = self.llm_client.send_prompt(EXTRACTION_PROMPT, invoice_text)
        problems: list[str] = []

        for attempt in range(1, self.max_attempts + 1):
            data = self.extract_json_from_reply(llm_reply)

            if data is None:
                problems = ["the reply is not a single JSON object"]
            elif data.get("not_an_invoice") is True:
                reason = str(data.get("reason", "not an invoice"))
                print(f"      attempt {attempt}: LLM says this is not an invoice ({reason})")
                return ExtractionResult(not_an_invoice_reason=reason, attempts=attempt)
            else:
                try:
                    invoice = Invoice.model_validate(data)
                    print(f"      attempt {attempt}: JSON accepted by Pydantic")
                    return ExtractionResult(invoice=invoice, attempts=attempt)
                except ValidationError as error:
                    problems = self.describe_validation_errors(error)

            print(f"      attempt {attempt}: {len(problems)} problem(s): {'; '.join(problems)}")
            if attempt == self.max_attempts:
                break

            # Show the LLM its own wrong reply and the exact problems, then ask again.
            conversation_so_far = [
                {"role": "user", "content": invoice_text},
                {"role": "assistant", "content": llm_reply},
            ]
            llm_reply = self.llm_client.send_prompt(
                EXTRACTION_PROMPT,
                CORRECTION_PROMPT.format(problems="\n".join(f"- {p}" for p in problems)),
                conversation_history=conversation_so_far,
            )

        return ExtractionResult(errors=problems, attempts=self.max_attempts)

    @staticmethod
    def extract_json_from_reply(llm_reply: str) -> dict | None:
        """Cut out the part from the first "{" to the last "}" and parse it."""
        try:
            parsed = json.loads(llm_reply[llm_reply.index("{"): llm_reply.rindex("}") + 1])
        except ValueError:
            return None
        return parsed if isinstance(parsed, dict) else None

    @staticmethod
    def describe_validation_errors(error: ValidationError) -> list[str]:
        """
        Pydantic error -> short lines the LLM can act on, e.g.
            "line_items.1.quantity: Input should be greater than 0"
            "vendor_gstin: Value error, must be a 15-character GSTIN like 08ABCDE1234F1Z5"
        """
        lines = []
        for problem in error.errors():
            field_path = ".".join(str(part) for part in problem["loc"]) or "(whole object)"
            lines.append(f"{field_path}: {problem['msg']}")
        return lines
