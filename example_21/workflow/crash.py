"""
crash.py: named places where a test can kill this process for real (part 2).

    CRASH_AT=after_refund python3 main.py resume --offline     -> the process dies with SIGKILL there

SIGKILL cannot be caught: no `finally`, no `atexit`, no flush. It is the closest a test gets to a
power cut or an out-of-memory kill. (A real power cut can also lose what the OS had not written to
disk yet; synchronous=FULL in store.py is what protects a COMMITTED transaction against that.)

In-process tests can set CRASH_HOOK to raise instead, to test the same points quickly.
"""
import os
import signal

POINTS = ("after_start", "after_claim", "after_refund", "after_checkpoint", "before_end")
CRASH_HOOK = None          # tests: a function(point) that raises


def crash_point(point: str) -> None:
    assert point in POINTS, point
    if CRASH_HOOK is not None:
        CRASH_HOOK(point)
    if os.environ.get("CRASH_AT") == point:
        os.kill(os.getpid(), signal.SIGKILL)
