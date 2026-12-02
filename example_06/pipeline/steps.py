"""
steps.py: the pipeline steps, built as parent and child classes.

    PipelineStep (abstract parent)
    ├── ExtractionStep       LLM: text -> validated Invoice (with self-correction)
    ├── BusinessRulesStep    code: do the numbers make sense together?
    ├── DuplicateCheckStep   code: did we already receive this invoice?
    ├── DecisionStep         code: APPROVED or NEEDS_REVIEW?
    └── SaveStep             code: store the invoice

Every step has the same shape: a `name` and a `run(context)` method.
The pipeline does not need to know what each step does; it just calls run().
Adding a new check later (e.g. "is this vendor on our approved list?") means
writing one more child class and adding it to the list in invoice_pipeline.py.

Notice that the LLM appears in ONE step only. Every DECISION (approve, review,
reject, duplicate) is made by plain code with fixed rules. This is a workflow
with one AI step, not an agent: in money matters, the path must be predictable.
"""
from abc import ABC, abstractmethod
from decimal import Decimal

from .context import InvoiceContext, ProcessingStatus
from .extractor import InvoiceExtractor
from .invoice_store import InvoiceStore
from .rules import find_business_rule_issues


class PipelineStep(ABC):
    name = "step"

    @abstractmethod
    def run(self, context: InvoiceContext) -> None:
        """Read from and write to the context. Call context.finish(...) to stop the pipeline."""


class ExtractionStep(PipelineStep):
    name = "extract"

    def __init__(self, extractor: InvoiceExtractor):
        self.extractor = extractor

    def run(self, context: InvoiceContext) -> None:
        result = self.extractor.extract(context.invoice_text)
        context.extraction_attempts = result.attempts

        if result.not_an_invoice_reason:
            context.finish(ProcessingStatus.REJECTED, f"not an invoice: {result.not_an_invoice_reason}")
        elif not result.succeeded:
            context.finish(ProcessingStatus.REJECTED,
                           f"could not read the invoice after {result.attempts} attempts")
            context.issues.extend(result.errors)
        else:
            context.invoice = result.invoice


class BusinessRulesStep(PipelineStep):
    name = "business rules"

    def run(self, context: InvoiceContext) -> None:
        issues = find_business_rule_issues(context.invoice)
        context.issues.extend(issues)
        print(f"      {len(issues)} issue(s) found" if issues else "      all rules passed")


class DuplicateCheckStep(PipelineStep):
    name = "duplicate check"

    def __init__(self, store: InvoiceStore):
        self.store = store

    def run(self, context: InvoiceContext) -> None:
        existing = self.store.find_existing(context.invoice)
        if existing:
            context.finish(ProcessingStatus.REJECTED,
                           f"duplicate of {context.invoice.invoice_number} already received from {existing['source']}")
        else:
            print("      not seen before")


class DecisionStep(PipelineStep):
    """Fixed rules, no LLM: the same invoice always gets the same decision."""

    name = "decision"

    def __init__(self, auto_approve_limit: Decimal):
        self.auto_approve_limit = auto_approve_limit

    def run(self, context: InvoiceContext) -> None:
        if context.issues:
            context.status, context.reason = ProcessingStatus.NEEDS_REVIEW, "business rule issues"
        elif context.invoice.total_amount > self.auto_approve_limit:
            context.status = ProcessingStatus.NEEDS_REVIEW
            context.reason = f"total above the auto-approve limit of Rs. {self.auto_approve_limit}"
        else:
            context.status, context.reason = ProcessingStatus.APPROVED, "all checks passed"
        print(f"      {context.status.value}: {context.reason}")


class SaveStep(PipelineStep):
    name = "save"

    def __init__(self, store: InvoiceStore):
        self.store = store

    def run(self, context: InvoiceContext) -> None:
        self.store.save(context.invoice, context.status.value, context.source)
        print(f"      saved as {context.status.value}")
