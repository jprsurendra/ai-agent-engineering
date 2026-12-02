"""
invoice_models.py: the SHAPE of a valid invoice, written with Pydantic.

WHY PYDANTIC?
    The LLM returns JSON text. Before we trust it, we must check:
        - are all fields there?             (vendor_gstin missing?)
        - is every value the right type?    ("ten" is not a number)
        - is every value allowed?           (quantity -2? GSTIN "12345"?)

    Pydantic does all of this from one class definition:
        invoice = Invoice.model_validate(data)   # raises ValidationError if anything is wrong

    The error messages are exact ("line_items.1.quantity: must be greater than 0"),
    so we can send them back to the LLM and ask it to fix its JSON
    (the self-correction loop in pipeline/extractor.py).

WHY Decimal AND NOT float FOR MONEY?
    float cannot store most decimals exactly:   0.1 + 0.2 == 0.30000000000000004
    Decimal can:                                Decimal("0.1") + Decimal("0.2") == Decimal("0.3")
    Accounts must add up to the paisa, so money is always Decimal.
"""
import re
from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Indian GSTIN: 2-digit state code + 10-character PAN + entity number + "Z" + check character
# Example: 08ABCDE1234F1Z5  (08 = Rajasthan)
GSTIN_PATTERN = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")

# Date formats we accept from the LLM (Indian invoices usually write day first).
ACCEPTED_DATE_FORMATS = ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y")


def clean_money(value):
    """
    Turn money text into something Decimal understands:
        "₹1,18,000/-"  -> "118000"
        "Rs. 2,500.00" -> "2500.00"
    Numbers (int/float) are passed through as text, so Decimal stays exact.
    """
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        text = value.replace("₹", "").replace("Rs.", "").replace("Rs", "").replace("INR", "")
        text = text.replace(",", "").replace("/-", "").strip()
        return text
    return value  # anything else: let Pydantic report a clear error


class LineItem(BaseModel):
    """One row of the invoice table."""

    # extra="forbid": an unknown field (e.g. "discount") is an error, not silently ignored.
    model_config = ConfigDict(extra="forbid")

    description: str = Field(min_length=1)
    quantity: Decimal = Field(gt=0)
    unit_price: Decimal = Field(ge=0)
    amount: Decimal = Field(ge=0)

    # mode="before": runs BEFORE Pydantic converts the value, so "2,500.00" becomes "2500.00" first.
    @field_validator("quantity", "unit_price", "amount", mode="before")
    @classmethod
    def remove_currency_symbols(cls, value):
        return clean_money(value)


class Invoice(BaseModel):
    """A complete invoice, as the LLM must return it."""

    model_config = ConfigDict(extra="forbid")

    vendor_name: str = Field(min_length=2)
    vendor_gstin: str
    invoice_number: str = Field(min_length=1)
    invoice_date: date
    line_items: list[LineItem] = Field(min_length=1)
    subtotal: Decimal = Field(ge=0)
    gst_rate_percent: Decimal = Field(ge=0, le=28)
    gst_amount: Decimal = Field(ge=0)
    total_amount: Decimal = Field(gt=0)

    @field_validator("subtotal", "gst_rate_percent", "gst_amount", "total_amount", mode="before")
    @classmethod
    def remove_currency_symbols(cls, value):
        if isinstance(value, str):
            value = value.replace("%", "")
        return clean_money(value)

    @field_validator("vendor_gstin", mode="before")
    @classmethod
    def check_gstin(cls, value):
        """'08abcde1234f1z5 ' -> '08ABCDE1234F1Z5', or a clear error."""
        gstin = str(value).strip().upper().replace(" ", "")
        if not GSTIN_PATTERN.match(gstin):
            raise ValueError("must be a 15-character GSTIN like 08ABCDE1234F1Z5")
        return gstin

    @field_validator("invoice_number", mode="before")
    @classmethod
    def clean_invoice_number(cls, value):
        return str(value).strip()

    @field_validator("invoice_date", mode="before")
    @classmethod
    def read_indian_date(cls, value):
        """Accept '2026-11-20', '20-11-2026', '20/11/2026' or '20.11.2026' (day first)."""
        if isinstance(value, str):
            for date_format in ACCEPTED_DATE_FORMATS:
                try:
                    return datetime.strptime(value.strip(), date_format).date()
                except ValueError:
                    continue
            raise ValueError("must be a date like 2026-11-20 (YYYY-MM-DD)")
        return value
