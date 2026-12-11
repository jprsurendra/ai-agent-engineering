"""
answer_check.py: every number in the explanation must come from the RESULT (or the question).

The code did the arithmetic; the explanation may only repeat it. Small models love to add
"that is 23% more than October" (computed in their head, often wrong) or to round
Rs 1,28,28,794 to "about 1.3 crore". We accept:

    - a number that is in the result or the question
    - the same number rounded (within 0.5% or 0.5)
    - Indian grouping (1,28,28,794), lakh / crore words, and a share written as a percentage
      (0.213 in the result -> "21.3%")
    - the number of rows in the result ("3 cities")

Anything else is `unsupported_number: <n>` and the answer is written again, once.
"""
import re

NUMBER = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(lakh|lac|crore|cr|%|k)?(?![\w])", re.IGNORECASE)
SCALE = {"lakh": 1e5, "lac": 1e5, "crore": 1e7, "cr": 1e7, "k": 1e3}


def numbers_in(text: str) -> list[tuple[float, str | None]]:
    found = []
    for digits, unit in NUMBER.findall(text):
        try:
            value = float(digits.replace(",", ""))
        except ValueError:
            continue
        unit = unit.lower() if unit else None
        found.append((value * SCALE.get(unit, 1), unit))
    return found


def result_numbers(result: dict) -> list[float]:
    cells = [result.get("value")] if result.get("kind") == "value" else \
        [cell for row in result.get("rows", []) for cell in row] + [result.get("total_rows"), len(result.get("rows", []))]
    values: list[float] = []
    for cell in cells:
        if isinstance(cell, bool) or cell is None:
            continue
        if isinstance(cell, (int, float)):
            values.append(float(cell))
        else:
            values += [value for value, _ in numbers_in(str(cell).replace("-", " "))]
    return values


def close(number: float, allowed: float, unit: str | None) -> bool:
    tolerance = 0.006 if unit in SCALE else 0.005        # "1.28 crore" is a rounding of 1,28,28,794
    if abs(number - allowed) <= max(0.5, abs(allowed) * tolerance):
        return True
    return unit == "%" and abs(allowed) <= 1 and abs(number - allowed * 100) <= 0.06


def unsupported_numbers(answer: str, result: dict, question: str) -> list[str]:
    allowed = result_numbers(result) + [value for value, _ in numbers_in(question)]
    bad = []
    for value, unit in numbers_in(answer):
        if not any(close(value, candidate, unit) for candidate in allowed):
            bad.append(f"{value:,.0f}" if value >= 1000 and value == int(value) else f"{value:g}{unit or ''}")
    return bad


def render(result: dict, max_rows: int = 20) -> str:
    """The result as text for the answer prompt and for people."""
    if result["kind"] == "value":
        return f"value: {result['value']}"
    rows = result["rows"][:max_rows]
    widths = [max(len(str(c)), *(len(str(r[i])) for r in rows)) if rows else len(str(c))
              for i, c in enumerate(result["columns"])]
    lines = ["  ".join(str(c).ljust(w) for c, w in zip(result["columns"], widths))]
    lines += ["  ".join(str(v).ljust(w) for v, w in zip(row, widths)) for row in rows]
    if result["total_rows"] > len(rows):
        lines.append(f"({result['total_rows']} rows in total, first {len(rows)} shown)")
    return "\n".join(lines)
