"""
context.py: the "folder" that travels through the pipeline for ONE invoice.

Every step reads what earlier steps put in it and adds its own result.
When a step decides the invoice cannot go further (for example a duplicate),
it calls finish(), and the pipeline stops running the remaining steps.
"""
from enum import Enum

from models import Invoice


class ProcessingStatus(str, Enum):
    APPROVED = "APPROVED"            # saved, can be paid automatically
    NEEDS_REVIEW = "NEEDS_REVIEW"    # saved, but a person must check it before payment
    REJECTED = "REJECTED"            # not saved (not an invoice, unreadable, or duplicate)


class InvoiceContext:
    def __init__(self, source: str, invoice_text: str):
        self.source = source                    # e.g. the file name
        self.invoice_text = invoice_text
        self.invoice: Invoice | None = None     # filled by ExtractionStep
        self.extraction_attempts = 0
        self.issues: list[str] = []             # problems a reviewer should see
        self.status: ProcessingStatus | None = None
        self.reason = ""                        # one line explaining the status
        self.finished = False                   # True = skip the remaining steps

    def finish(self, status: ProcessingStatus, reason: str):
        """Stop the pipeline here with a final status."""
        self.status = status
        self.reason = reason
        self.finished = True
