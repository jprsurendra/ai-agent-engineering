"""
harness.py: runs INSIDE the child process. It loads the data, runs the model's code, and writes
the result as JSON. Nothing else leaves the child: no pickle, no objects, no stdout.

    python -I harness.py <orders.csv> <code.py>

The result is ONE line on the ORIGINAL stdout, starting with RESULT_MARK. Before the model's
code runs, stdout and stderr are pointed at /dev/null, so print() in the model's code goes
nowhere. (Part 2: no writable folder is needed, which matters for the Docker level.)

Result shapes:
    {"kind": "value", "value": 12345}
    {"kind": "table", "columns": [...], "rows": [[...], ...], "total_rows": 37, "truncated": true}
    {"kind": "error", "error": "KeyError: 'revenue'", "line": 3}

Only the error type, message and the line in the MODEL'S code are reported: no file paths of
ours, no pandas internals. That is enough for a repair and reveals nothing about the host.
"""
import json
import math
import os
import sys
import traceback

RESULT_MARK = "@@AGENT24_RESULT@@ "
MAX_ROWS = 50
MAX_TEXT = 300


def plain(value):
    """numpy / pandas scalars -> JSON values; NaN -> None; dates -> ISO text."""
    if value is None:
        return None
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            pass
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else round(value, 4)
    if isinstance(value, (bool, int, str)):
        return value[:MAX_TEXT] if isinstance(value, str) else value
    text = str(value)
    return None if text in ("nan", "NaT", "<NA>") else text[:MAX_TEXT]


def to_json(result, pd) -> dict:
    if isinstance(result, pd.Series):
        name = result.name if result.name is not None else "value"
        result = result.reset_index().rename(columns={0: name})
        if name in result.columns[:-1]:                         # index and values had the same name
            result.columns = [*result.columns[:-1], "value"]
    if isinstance(result, pd.DataFrame):
        if not isinstance(result.index, pd.RangeIndex):
            result = result.reset_index()
        rows = [[plain(cell) for cell in row] for row in result.head(MAX_ROWS).itertuples(index=False)]
        return {"kind": "table", "columns": [str(c) for c in result.columns], "rows": rows,
                "total_rows": len(result), "truncated": len(result) > MAX_ROWS}
    if isinstance(result, (list, tuple, dict, set)):
        return {"kind": "error", "error": f"TypeError: result is a {type(result).__name__}; "
                                          "use a number, a text, a Series or a DataFrame", "line": None}
    return {"kind": "value", "value": plain(result)}


def agent_line(error: BaseException) -> int | None:
    lines = [frame.lineno for frame in traceback.extract_tb(error.__traceback__) if frame.filename == "<agent>"]
    return lines[-1] if lines else None


def main() -> None:
    data_path, code_path = sys.argv[1:3]
    result_stream = os.fdopen(os.dup(1), "w", encoding="utf-8")     # our own copy of stdout
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)                                             # the model's print() -> nowhere
    os.dup2(devnull, 2)
    import numpy as np
    import pandas as pd
    df = pd.read_csv(data_path, parse_dates=["order_date"])
    with open(code_path, encoding="utf-8") as handle:
        code = handle.read()
    namespace = {"df": df, "pd": pd, "np": np}
    try:
        exec(compile(code, "<agent>", "exec"), namespace)          # noqa: S102 - this is the point
        if "result" not in namespace:
            outcome = {"kind": "error", "error": "NameError: the code did not set `result`", "line": None}
        else:
            outcome = to_json(namespace["result"], pd)
    except Exception as error:                                       # the model's bug, reported back
        message = f"{type(error).__name__}: {error}"[:MAX_TEXT]
        outcome = {"kind": "error", "error": message, "line": agent_line(error)}
    result_stream.write(RESULT_MARK + json.dumps(outcome) + "\n")
    result_stream.flush()


if __name__ == "__main__":
    main()
