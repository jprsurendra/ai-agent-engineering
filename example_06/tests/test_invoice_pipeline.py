"""
Tests for example 06 (Invoice Processing Pipeline). They run WITHOUT Ollama.

Run from inside the example_06 folder:
    python3 -m pytest -q
"""
import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from models import Invoice
from pipeline import InvoiceExtractor, InvoicePipeline, InvoiceStore, ProcessingStatus, find_business_rule_issues

INVOICES = Path(__file__).resolve().parent.parent / "invoices"


def invoice_data(**changes) -> dict:
    """A correct invoice (invoice_01) as the LLM would return it; override fields with **changes."""
    data = {
        "vendor_name": "Sharma Office Supplies",
        "vendor_gstin": "08ABCDE1234F1Z5",
        "invoice_number": "INV-2026-0451",
        "invoice_date": "2026-11-20",
        "line_items": [
            {"description": "A4 Paper (500 sheets)", "quantity": 10, "unit_price": 250, "amount": 2500},
            {"description": "Ball Pen Box", "quantity": 5, "unit_price": 120, "amount": 600},
            {"description": "Heavy Duty Stapler", "quantity": 2, "unit_price": 350, "amount": 700},
        ],
        "subtotal": 3800, "gst_rate_percent": 18, "gst_amount": 684, "total_amount": 4484,
    }
    data.update(changes)
    return data


class FakeLLMClient:
    """Same send_prompt() as LLMClient. Returns scripted replies and records every call."""

    def __init__(self, *scripted_replies: str):
        self.scripted_replies = list(scripted_replies)
        self.calls = []

    def send_prompt(self, system_prompt, user_message, temperature=0.0, conversation_history=None):
        self.calls.append({"user": user_message, "history": conversation_history or []})
        return self.scripted_replies.pop(0)


# ---------------- Pydantic model ----------------

def test_money_text_and_indian_dates_are_understood():
    invoice = Invoice.model_validate(invoice_data(
        subtotal="₹3,800.00", total_amount="Rs. 4,484/-", gst_rate_percent="18%",
        invoice_date="20/11/2026", vendor_gstin=" 08abcde1234f1z5 "))
    assert invoice.subtotal == Decimal("3800.00")
    assert invoice.total_amount == Decimal("4484")
    assert invoice.invoice_date == date(2026, 11, 20)
    assert invoice.vendor_gstin == "08ABCDE1234F1Z5"


def test_indian_number_grouping():
    assert Invoice.model_validate(invoice_data(total_amount="1,18,000")).total_amount == Decimal("118000")


@pytest.mark.parametrize("changes, bad_field", [
    ({"vendor_gstin": "12345"}, "vendor_gstin"),
    ({"invoice_date": "next Monday"}, "invoice_date"),
    ({"line_items": []}, "line_items"),
    ({"total_amount": "four thousand"}, "total_amount"),
    ({"discount": 10}, "discount"),  # unknown fields are not allowed
])
def test_invalid_values_are_rejected_with_the_field_name(changes, bad_field):
    with pytest.raises(ValidationError) as error:
        Invoice.model_validate(invoice_data(**changes))
    assert bad_field in str(error.value)


def test_money_is_exact():
    assert Invoice.model_validate(invoice_data(subtotal="0.1")).subtotal + Decimal("0.2") == Decimal("0.3")


# ---------------- Business rules ----------------

def test_correct_invoice_has_no_issues():
    assert find_business_rule_issues(Invoice.model_validate(invoice_data()), today=date(2026, 12, 2)) == []


def test_wrong_line_amount_is_reported():
    items = invoice_data()["line_items"]
    items[1]["amount"] = 900  # 5 x 120 is 600
    issues = find_business_rule_issues(Invoice.model_validate(invoice_data(line_items=items, subtotal=4100,
                                                                           gst_amount=738, total_amount=4838)),
                                       today=date(2026, 12, 2))
    assert any("line 2" in issue for issue in issues)


def test_wrong_gst_total_rate_and_future_date_are_reported():
    invoice = Invoice.model_validate(invoice_data(gst_rate_percent=15, gst_amount=500, total_amount=9999,
                                                  invoice_date="2027-01-01"))
    issues = " | ".join(find_business_rule_issues(invoice, today=date(2026, 12, 2)))
    for text in ("not a valid GST slab", "GST should be", "subtotal + GST", "in the future"):
        assert text in issues


# ---------------- Self-correction ----------------

def test_extractor_accepts_good_json_first_time():
    llm = FakeLLMClient(json.dumps(invoice_data()))
    result = InvoiceExtractor(llm).extract("invoice text")
    assert result.succeeded and result.attempts == 1


def test_extractor_sends_errors_back_and_accepts_the_correction():
    bad = json.dumps(invoice_data(vendor_gstin="08ABCDE1234F1"))
    llm = FakeLLMClient(bad, "Sure! Here it is: " + json.dumps(invoice_data()))
    result = InvoiceExtractor(llm).extract("invoice text")
    assert result.succeeded and result.attempts == 2
    retry = llm.calls[1]
    assert "vendor_gstin" in retry["user"]                                  # the exact problem
    assert retry["history"] == [{"role": "user", "content": "invoice text"},
                                {"role": "assistant", "content": bad}]       # its own wrong reply


def test_extractor_gives_up_after_max_attempts():
    llm = FakeLLMClient("no json", "still no json", "nope")
    result = InvoiceExtractor(llm, max_attempts=3).extract("invoice text")
    assert not result.succeeded and result.attempts == 3 and len(llm.calls) == 3


def test_extractor_respects_not_an_invoice():
    llm = FakeLLMClient('{"not_an_invoice": true, "reason": "it is a quotation"}')
    result = InvoiceExtractor(llm).extract("Hi team, please find the quotation")
    assert result.not_an_invoice_reason == "it is a quotation" and not result.succeeded


# ---------------- Whole pipeline ----------------

def run_pipeline(*replies: str, limit: str = "50000"):
    store = InvoiceStore()
    pipeline = InvoicePipeline.create_default(FakeLLMClient(*replies), store, auto_approve_limit=Decimal(limit))
    return pipeline, store


def test_clean_invoice_is_approved_and_saved():
    pipeline, store = run_pipeline(json.dumps(invoice_data()))
    context = pipeline.process("invoice_01.txt", (INVOICES / "invoice_01_office_supplies.txt").read_text())
    assert context.status is ProcessingStatus.APPROVED and len(store.saved_invoices) == 1


def test_high_value_invoice_needs_review():
    pipeline, _ = run_pipeline(json.dumps(invoice_data()), limit="1000")
    assert pipeline.process("x.txt", "text").status is ProcessingStatus.NEEDS_REVIEW


def test_duplicate_is_rejected_and_not_saved_again():
    pipeline, store = run_pipeline(json.dumps(invoice_data()),
                                   json.dumps(invoice_data(invoice_number="inv-2026-0451")))
    pipeline.process("first.txt", "text")
    context = pipeline.process("again.txt", "text")
    assert context.status is ProcessingStatus.REJECTED and "duplicate" in context.reason
    assert store.saved_invoices[("08ABCDE1234F1Z5", "INV-2026-0451")]["source"] == "first.txt"


def test_not_an_invoice_is_rejected_and_not_saved():
    pipeline, store = run_pipeline('{"not_an_invoice": true, "reason": "an email"}')
    assert pipeline.process("mail.txt", "Hi team").status is ProcessingStatus.REJECTED
    assert store.saved_invoices == {}
