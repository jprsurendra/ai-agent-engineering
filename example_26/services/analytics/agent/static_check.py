"""
static_check.py: rejects code that is OBVIOUSLY not data analysis, before it runs.

It looks at the syntax tree, not at text, so `x = "import os"` is fine and `import os` is not.

Refused:
    import / from ... import           pd and np are already there
    open, exec, eval, compile, __import__, getattr, setattr, globals, vars, input, breakpoint, ...
    any attribute starting with "_"     ().__class__.__subclasses__() and friends
    a text containing "__"              df.query("__import__('os')") and similar
    .read_*(...) and .to_*(...) file    reading or writing files (to_frame, to_list, to_numpy,
      methods, np.load / save / ...     to_datetime, ... are allowed: they do not touch files)

WHAT THIS IS NOT: a security boundary. It is a denylist, and a denylist is never complete.
Part 2's red team MEASURES bypasses that use only plain attribute names:
    pd.compat.os.system(...)            pandas imports os and the attribute is public
    pd.core.common.builtins.open(...)   the builtins module, reachable the same way
    pd.io.common.urlopen(...)           the network
    np.genfromtxt('/any/file')          a file reader that is not called read_*
Blocking those four only invites the next four. The boundary is the OPERATING SYSTEM
(agent/sandbox.py); this check exists to give the model a fast, clear "no" for honest mistakes.
"""
import ast

BLOCKED_NAMES = {"open", "exec", "eval", "compile", "__import__", "getattr", "setattr", "delattr", "globals",
                 "locals", "vars", "input", "breakpoint", "help", "exit", "quit", "memoryview", "__builtins__"}
SAFE_TO = {"to_frame", "to_list", "to_numpy", "to_dict", "to_string", "to_datetime", "to_numeric", "to_timedelta",
           "to_period", "to_timestamp", "to_records", "to_markdown"}
FILE_FUNCTIONS = {"load", "save", "savez", "savez_compressed", "savetxt", "fromfile", "tofile", "memmap"}


def static_problems(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return [f"SyntaxError on line {error.lineno}: {error.msg}"]
    problems = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            problems.append(f"line {line}: import is not allowed (pd and np are already there)")
        elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            problems.append(f"line {line}: `{node.id}` is not allowed")
        elif isinstance(node, ast.Attribute):
            name = node.attr
            if name.startswith("_"):
                problems.append(f"line {line}: attribute `{name}` is not allowed")
            elif (name.startswith("read_") or (name.startswith("to_") and name not in SAFE_TO)
                  or name in FILE_FUNCTIONS):
                problems.append(f"line {line}: `{name}` reads or writes files; use `df`")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            problems.append(f"line {line}: text with '__' is not allowed")
    return sorted(set(problems), key=lambda p: (len(p.split(":")[0]), p))
