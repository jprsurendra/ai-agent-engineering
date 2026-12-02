"""
invoice_pipeline.py: runs the steps, in order, for one invoice at a time.

    text ─► extract ─► business rules ─► duplicate check ─► decision ─► save
             (LLM)        (code)            (code)           (code)     (code)

A step can stop the pipeline early (context.finish). For example a duplicate
invoice never reaches "decision" or "save".
"""
from decimal import Decimal

from llm import LLMClient
from .context import InvoiceContext
from .extractor import InvoiceExtractor
from .invoice_store import InvoiceStore
from .steps import (BusinessRulesStep, DecisionStep, DuplicateCheckStep, ExtractionStep,
                    PipelineStep, SaveStep)


class InvoicePipeline:
    def __init__(self, steps: list[PipelineStep]):
        self.steps = steps

    @classmethod
    def create_default(cls, llm_client: LLMClient, store: InvoiceStore,
                       auto_approve_limit: Decimal = Decimal("50000"), max_attempts: int = 3) -> "InvoicePipeline":
        """The standard pipeline. Build your own list of steps to add, remove or reorder checks."""
        return cls([
            ExtractionStep(InvoiceExtractor(llm_client, max_attempts=max_attempts)),
            BusinessRulesStep(),
            DuplicateCheckStep(store),
            DecisionStep(auto_approve_limit),
            SaveStep(store),
        ])

    def process(self, source: str, invoice_text: str) -> InvoiceContext:
        """Run every step for one invoice and return the filled context."""
        context = InvoiceContext(source, invoice_text)
        for step in self.steps:
            print(f"   [{step.name}]")
            step.run(context)
            if context.finished:
                print(f"      stopped: {context.status.value} ({context.reason})")
                break
        return context
