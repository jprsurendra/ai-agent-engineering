"""
invoice_store.py: a FAKE accounts database (a dict), used for duplicate checks and saving.

In a real system this is a database table with a UNIQUE constraint on
(vendor_gstin, invoice_number): the same vendor never issues the same invoice
number twice, so a second copy means the invoice was sent again.
"""
from models import Invoice


class InvoiceStore:
    def __init__(self):
        # (vendor_gstin, invoice_number) -> {"invoice": Invoice, "status": str, "source": str}
        self.saved_invoices: dict[tuple[str, str], dict] = {}

    @staticmethod
    def key_of(invoice: Invoice) -> tuple[str, str]:
        # Normalise the number so "inv-2026-0451" and "INV-2026-0451" count as the same.
        return invoice.vendor_gstin, invoice.invoice_number.upper().replace(" ", "")

    def find_existing(self, invoice: Invoice) -> dict | None:
        return self.saved_invoices.get(self.key_of(invoice))

    def save(self, invoice: Invoice, status: str, source: str):
        self.saved_invoices[self.key_of(invoice)] = {"invoice": invoice, "status": status, "source": source}
