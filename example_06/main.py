"""
main.py: Invoice Processing Pipeline.

How to run (from inside this folder):
    cd example_06
    python3 main.py                                  # every file in invoices/
    python3 main.py invoices/invoice_02_math_error.txt   # one file
    python3 -m pytest -q                             # tests, no Ollama needed

Needs a .env file (here or in a parent folder) with BASE_URL, API_KEY and MODEL.
"""
import os
import sys
from decimal import Decimal
from pathlib import Path

from dotenv import load_dotenv

from llm import LLMClient
from pipeline import InvoicePipeline, InvoiceStore

INVOICE_FOLDER = Path(__file__).parent / "invoices"


def print_summary(results):
    """One line per invoice: what happened and why."""
    print("\n" + "#" * 100)
    print(f"{'FILE':<38}{'STATUS':<14}{'TOTAL (Rs.)':>12}   REASON")
    print("#" * 100)
    for context in results:
        total = f"{context.invoice.total_amount:,.2f}" if context.invoice else "-"
        print(f"{context.source:<38}{context.status.value:<14}{total:>12}   {context.reason}")
        for issue in context.issues:
            print(f"{'':<52}   - {issue}")


if __name__ == "__main__":
    load_dotenv()  # reads BASE_URL, API_KEY and MODEL from the .env file

    llm_params = {"base_url": os.environ["BASE_URL"],
                  "api_key": os.environ["API_KEY"],
                  "model_name": os.environ["MODEL"]}
    llm_client = LLMClient(**llm_params)

    store = InvoiceStore()  # shared by all invoices, so duplicates can be found
    pipeline = InvoicePipeline.create_default(llm_client, store, auto_approve_limit=Decimal("50000"))

    files = [Path(name) for name in sys.argv[1:]] or sorted(INVOICE_FOLDER.glob("*.txt"))

    results = []
    for invoice_file in files:
        print("\n" + "=" * 100)
        print(f"Processing {invoice_file.name}")
        results.append(pipeline.process(invoice_file.name, invoice_file.read_text(encoding="utf-8")))

    print_summary(results)
