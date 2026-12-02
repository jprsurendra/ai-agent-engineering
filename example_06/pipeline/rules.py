"""
rules.py: business rules that a well-formed invoice must ALSO pass.

Pydantic (models/) checks that each value has the right TYPE and FORMAT.
These rules check that the values make SENSE TOGETHER:

    10 x 250.00 must equal the line amount 2500.00
    the line amounts must add up to the subtotal
    subtotal x GST rate must equal the GST amount
    subtotal + GST must equal the total
    the GST rate must be a real Indian GST slab
    the invoice date must not be in the future

A broken rule does NOT mean the extraction failed. It usually means the invoice
itself has a mistake, so a human must look at it. That is why these problems are
"issues" for a reviewer, and are never sent back to the LLM to "fix".

Plain functions, no LLM: rules must give the same answer every time.
"""
from datetime import date
from decimal import Decimal

from models import Invoice

TOLERANCE = Decimal("1.00")             # allow up to Rs. 1 difference for rounding
GST_SLABS = {Decimal(rate) for rate in ("0", "5", "12", "18", "28")}


def money_differs(a: Decimal, b: Decimal) -> bool:
    return abs(a - b) > TOLERANCE


def find_business_rule_issues(invoice: Invoice, today: date | None = None) -> list[str]:
    """Return a list of human-readable issues. An empty list means the invoice looks right."""
    today = today or date.today()
    issues = []

    for number, item in enumerate(invoice.line_items, start=1):
        expected = item.quantity * item.unit_price
        if money_differs(expected, item.amount):
            issues.append(f"line {number} ({item.description}): {item.quantity} x {item.unit_price} "
                          f"= {expected}, but the invoice says {item.amount}")

    line_total = sum((item.amount for item in invoice.line_items), Decimal("0"))
    if money_differs(line_total, invoice.subtotal):
        issues.append(f"line amounts add up to {line_total}, but the subtotal is {invoice.subtotal}")

    if invoice.gst_rate_percent not in GST_SLABS:
        issues.append(f"GST rate {invoice.gst_rate_percent}% is not a valid GST slab (0, 5, 12, 18, 28)")

    expected_gst = (invoice.subtotal * invoice.gst_rate_percent / 100).quantize(Decimal("0.01"))
    if money_differs(expected_gst, invoice.gst_amount):
        issues.append(f"GST should be {expected_gst} ({invoice.gst_rate_percent}% of {invoice.subtotal}), "
                      f"but the invoice says {invoice.gst_amount}")

    expected_total = invoice.subtotal + invoice.gst_amount
    if money_differs(expected_total, invoice.total_amount):
        issues.append(f"subtotal + GST = {expected_total}, but the total is {invoice.total_amount}")

    if invoice.invoice_date > today:
        issues.append(f"invoice date {invoice.invoice_date} is in the future")

    return issues
