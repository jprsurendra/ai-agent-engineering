"""
example_06: Invoice Processing Pipeline.

Turns messy invoice text into checked, structured data:

    text ─► extract ─► business rules ─► duplicate check ─► decision ─► save
             (LLM)        (code)            (code)           (code)     (code)

New ideas in this example:
    1. Structured extraction with Pydantic (models/invoice_models.py)
    2. Self-correction: Pydantic's errors are sent back to the LLM (pipeline/extractor.py)
    3. Business rules in code, never "fixed" by the LLM (pipeline/rules.py)
    4. A WORKFLOW with one AI step: every decision is made by code (pipeline/steps.py)

How to run (from inside this folder):
    cd example_06
    python3 main.py
    python3 -m pytest -q
"""
