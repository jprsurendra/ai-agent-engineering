"""
codegen.py: turns the model's reply into code we are willing to run, or into a short reason why not.

The model is asked for one ```python block. Small models also answer in prose, put two blocks,
forget `result`, or write `print(...)` instead. Each case gets a reason the model can act on in
its repair attempt.

This is about USEFULNESS, not security: part 2's sandbox decides what code may do.
"""
import ast
import re
from dataclasses import dataclass

from llm.llm_json import strip_think

FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
MAX_CODE_CHARS = 4000


@dataclass(frozen=True)
class Extracted:
    code: str | None
    problem: str | None = None


def extract_code(reply: str) -> Extracted:
    text = strip_think(reply)
    blocks = [b.strip() for b in FENCE.findall(text) if b.strip()]
    if len(blocks) > 1:
        code = "\n\n".join(blocks)                      # e.g. a helper block, then the main block
    elif blocks:
        code = blocks[0]
    elif "result" in text and "=" in text:
        code = text.strip().strip("`")                  # code without a fence
    else:
        return Extracted(None, "no python code block in your reply")
    if len(code) > MAX_CODE_CHARS:
        return Extracted(None, f"code too long ({len(code)} characters, at most {MAX_CODE_CHARS})")
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return Extracted(None, f"SyntaxError on line {error.lineno}: {error.msg}")
    assigned = {target.id for node in ast.walk(tree) if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign))
                for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
                if isinstance(target, ast.Name)}
    if "result" not in assigned:
        return Extracted(None, "the code never assigns the variable `result`")
    return Extracted(code)
