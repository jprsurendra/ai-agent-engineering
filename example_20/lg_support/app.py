"""
app.py: the SAME support graph (same nodes, same routers, same wiring) on LangGraph.

What changes from part 1 is only the engine:
    graphkit.StateGraph + SqliteCheckpointer + graphkit.interrupt
 -> langgraph.graph.StateGraph + SqliteSaver + langgraph.types.interrupt / Command(resume=...)

LangGraphApp gives the same small API as graphkit's CompiledGraph (invoke, resume, get_state,
history), so the parity tests run the same scenarios on both engines. It also adds the guards
LangGraph does NOT have by default, each one measured in tests/test_langgraph_behaviour.py:

    LangGraph, measured                                   the adapter
    new input on a WAITING thread: merged into it, the    refuses (ThreadStateError)
      new message joins the old ticket's lists
    new input on a FINISHED thread: merged into the old   refuses: one ticket = one thread
      state (old facts stay, reducers keep adding)
    Command(resume=...) when nothing waits: silently      refuses
      does nothing
    a resume value that makes the node fail is SAVED;     validates the answer (ApprovalDecision,
      every later resume replays the bad value            same amount) BEFORE LangGraph sees it
    node output is not validated against the Pydantic     a final Pydantic check of the state
      state (a wrong type is stored as it is)             after every call

Checkpoint loading: LangGraph's msgpack serializer can rebuild Python objects. By default it
accepts any class (with a warning); we pass an allowlist, so a tampered checkpoint file cannot
make it build anything else. (Part 1 stores plain JSON and rebuilds it with Pydantic.)
"""
import operator
import sqlite3
from pathlib import Path
from typing import Annotated, Any, Literal

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph
from langgraph.types import Command, interrupt
from pydantic import Field

from graphkit import RunResult, ThreadStateError
from shop.policies import PolicySearch
from shop.store import Shop
from support.build import wire
from support.nodes import ChatModel, make_nodes
from support.state import ApprovalDecision, RefundPlan, SupportState

Durability = Literal["sync", "async", "exit"]


class LGSupportState(SupportState):
    """Same fields; LangGraph reads reducers from Annotated types instead of a dict."""
    facts: Annotated[list[str], operator.add] = Field(default_factory=list)
    trail: Annotated[list[str], operator.add] = Field(default_factory=list)


class LangGraphApp:
    def __init__(self, compiled, saver: SqliteSaver, max_steps: int = 25, durability: Durability = "sync"):
        self.compiled = compiled
        self.saver = saver
        self.max_steps = max_steps
        self.durability = durability          # LangGraph's default is "async"; see tests/test_crash.py

    def _config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": self.max_steps}

    # ---- same API as graphkit.CompiledGraph ---------------------------------------------
    def invoke(self, values: dict | None, thread_id: str) -> RunResult:
        snapshot = self.compiled.get_state(self._config(thread_id))
        # Measured: after a crash in durability="async", snapshot.next can be EMPTY although the run
        # is unfinished (the task's writes were saved, the next checkpoint was not). snapshot.tasks
        # still lists that task; for a finished run it is empty. So "unfinished" means tasks.
        unfinished = bool(snapshot.tasks) and not snapshot.interrupts
        if values is None:
            if not unfinished:
                raise ThreadStateError(f"thread {thread_id!r} has no unfinished run to continue")
            return self._run(None, thread_id)
        if snapshot.interrupts:
            raise ThreadStateError(f"thread {thread_id!r} is interrupted; call resume()")
        if unfinished:
            raise ThreadStateError(f"thread {thread_id!r} is running; call invoke(None)")
        if snapshot.values:
            raise ThreadStateError(f"thread {thread_id!r} already holds a ticket; use a new thread id")
        SupportState.model_validate(values)                     # fail before anything is stored
        return self._run(values, thread_id)

    def resume(self, thread_id: str, value: Any) -> RunResult:
        snapshot = self.compiled.get_state(self._config(thread_id))
        if not snapshot.interrupts:
            raise ThreadStateError(f"thread {thread_id!r} is not waiting for an answer")
        plan = snapshot.values.get("refund")
        decision = ApprovalDecision.model_validate(value)        # a bad answer never reaches LangGraph
        if plan is not None and decision.amount != plan.amount:
            raise ValueError(f"approval is for Rs {decision.amount}, but the refund is Rs {plan.amount}")
        return self._run(Command(resume=decision.model_dump()), thread_id)

    def get_state(self, thread_id: str) -> SupportState | None:
        values = self.compiled.get_state(self._config(thread_id)).values
        return SupportState.model_validate(dict(values)) if values else None

    def history(self, thread_id: str) -> list[tuple[int, str, str]]:
        """(step, what wrote it, next nodes), oldest first."""
        rows = []
        for snapshot in self.compiled.get_state_history(self._config(thread_id)):
            writes = snapshot.metadata.get("source", "")
            rows.append((snapshot.metadata.get("step", -1), writes, ",".join(snapshot.next) or "__end__"))
        return list(reversed(rows))

    def close(self) -> None:
        self.saver.conn.close()

    # ---- one call -------------------------------------------------------------------
    def _run(self, payload, thread_id: str) -> RunResult:
        steps: list[str] = []
        for chunk in self.compiled.stream(payload, self._config(thread_id), stream_mode="updates",
                                          durability=self.durability):
            steps += [name for name in chunk if name != "__interrupt__"]
        snapshot = self.compiled.get_state(self._config(thread_id))
        state = SupportState.model_validate(dict(snapshot.values))      # LangGraph did not check node output
        if snapshot.interrupts:
            return RunResult(thread_id, "interrupted", state, snapshot.interrupts[0].value, steps)
        return RunResult(thread_id, "done", state, None, steps)


def build_lg_app(model: ChatModel, data_dir: str | Path, refund_limit: int = 1000,
                 durability: Durability = "sync") -> tuple[LangGraphApp, Shop]:
    data = Path(data_dir)
    data.mkdir(parents=True, exist_ok=True)
    shop = Shop(data / "shop.db")
    nodes = make_nodes(model, shop, PolicySearch(), refund_limit, ask_person=interrupt)
    serde = JsonPlusSerializer(allowed_msgpack_modules=[RefundPlan, LGSupportState])
    saver = SqliteSaver(sqlite3.connect(data / "lg_checkpoints.db", check_same_thread=False), serde=serde)
    compiled = wire(StateGraph(LGSupportState), nodes).compile(checkpointer=saver)
    return LangGraphApp(compiled, saver, durability=durability), shop
