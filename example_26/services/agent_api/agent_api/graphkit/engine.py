"""
engine.py (copied unchanged from example 20): a small graph engine written by hand, so that LangGraph (part 2) holds no magic.

A graph is three things:
    state   one Pydantic model that every node reads (SupportState in support/state.py)
    nodes   plain functions: node(state) -> dict of the fields it changes (or None)
    edges   which node runs next: fixed (add_edge) or chosen by a router function
            from the state (add_conditional_edges)

The engine runs one node at a time:

    state = input
    node  = the node after START
    loop:
        update = node(copy of state)          the node cannot change the state behind our back
        state  = merge(state, update)         reducers (e.g. list + list), then Pydantic checks it
        next   = edge or router(state)
        save checkpoint (state, next)         graphkit/checkpoint.py
        stop at END, at an interrupt, or at max_steps

Design choices (each one is tested in tests/test_engine.py):
    - compile() checks the graph BEFORE it runs: unknown nodes, a node with no way out,
      unreachable nodes, a node that can never reach END. Mistakes show up at start, not
      in the middle of a customer's ticket.
    - every update is validated: a node that writes an unknown field or a wrong type fails
      AT THAT NODE (NodeUpdateError), not three nodes later.
    - a router must return one of its declared labels (RoutingError otherwise).
    - max_steps stops a loop that never ends (validate -> answer -> validate -> ...).
    - interrupt(payload) pauses the graph for a person. On resume the node runs AGAIN from
      its first line and interrupt() returns the person's answer. So code BEFORE interrupt()
      runs twice: keep it free of side effects. (LangGraph works the same way.)
    - a node that crashes leaves the last checkpoint as it was: invoke(None, thread) runs
      that node again. Checkpoints are taken BETWEEN nodes, never inside one.
"""
import contextvars
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from .checkpoint import SqliteCheckpointer

START = "__start__"
END = "__end__"

S = TypeVar("S", bound=BaseModel)
Node = Callable[[Any], dict | None]
Router = Callable[[Any], str]


class GraphError(ValueError):
    """The graph is built wrongly (found by compile())."""


class NodeUpdateError(RuntimeError):
    """A node returned an update that does not fit the state."""


class RoutingError(RuntimeError):
    """A router returned a label it did not declare."""


class StepLimitExceeded(RuntimeError):
    """More than max_steps nodes in one call: probably a loop without an exit."""


class ThreadStateError(RuntimeError):
    """The call does not fit the thread, e.g. resume() on a thread that is not waiting."""


class _Interrupted(Exception):
    def __init__(self, payload: Any):
        super().__init__("graph interrupted")
        self.payload = payload


@dataclass
class _ResumeSlot:
    value: Any
    used: bool = False


_RESUME: contextvars.ContextVar[_ResumeSlot | None] = contextvars.ContextVar("_RESUME", default=None)


def interrupt(payload: Any) -> Any:
    """Ask a person. The first time it stops the graph; after resume(value) it returns value.
    payload must be JSON-serialisable: it is stored in the checkpoint. One interrupt per node."""
    slot = _RESUME.get()
    if slot is None:
        raise _Interrupted(payload)
    if slot.used:
        raise GraphError("this engine supports one interrupt() per node")
    slot.used = True
    return slot.value


@dataclass
class RunResult(Generic[S]):
    thread_id: str
    status: str                       # "done" or "interrupted"
    state: S
    interrupt: Any = None             # the question for the person, if interrupted
    steps: list[str] = field(default_factory=list)   # nodes run by THIS call


class StateGraph(Generic[S]):
    def __init__(self, schema: type[S], reducers: dict[str, Callable[[Any, Any], Any]] | None = None):
        self.schema = schema
        self.reducers = dict(reducers or {})
        self.nodes: dict[str, Node] = {}
        self.edges: dict[str, list[str]] = {}
        self.routers: dict[str, tuple[Router, dict[str, str]]] = {}

    def add_node(self, name: str, function: Node) -> "StateGraph[S]":
        if name in (START, END) or name in self.nodes:
            raise GraphError(f"bad or duplicate node name: {name!r}")
        self.nodes[name] = function
        return self

    def add_edge(self, source: str, target: str) -> "StateGraph[S]":
        self.edges.setdefault(source, []).append(target)
        return self

    def add_conditional_edges(self, source: str, router: Router, routes: dict[str, str]) -> "StateGraph[S]":
        if source in self.routers:
            raise GraphError(f"{source!r} already has a router")
        self.routers[source] = (router, dict(routes))
        return self

    def targets(self, source: str) -> list[str]:
        return self.edges.get(source, []) + list(self.routers.get(source, (None, {}))[1].values())

    def problems(self) -> list[str]:
        found = [f"reducer for unknown field {key!r}" for key in self.reducers if key not in self.schema.model_fields]
        for source in set(self.edges) | set(self.routers):
            if source != START and source not in self.nodes:
                found.append(f"edge from unknown node {source!r}")
            found += [f"edge {source!r} -> unknown node {target!r}"
                      for target in self.targets(source) if target != END and target not in self.nodes]
        for source in [START, *self.nodes]:
            ways_out = len(self.edges.get(source, [])) + (source in self.routers)
            if ways_out == 0:
                found.append("START has no edge" if source == START else f"node {source!r} has no way out")
            elif ways_out > 1:
                found.append(f"node {source!r} has {ways_out} ways out; use one router to choose")
        reachable = self._reach(START)
        found += [f"node {name!r} can never run" for name in self.nodes if name not in reachable]
        found += [f"node {name!r} can never reach END" for name in self.nodes
                  if name in reachable and END not in self._reach(name)]
        return found

    def _reach(self, start: str) -> set[str]:
        seen, todo = set(), [start]
        while todo:
            name = todo.pop()
            for target in self.targets(name):
                if target not in seen:
                    seen.add(target)
                    todo.append(target)
        return seen

    def compile(self, checkpointer: SqliteCheckpointer, max_steps: int = 25) -> "CompiledGraph[S]":
        found = self.problems()
        if found:
            raise GraphError("graph is not valid:\n  " + "\n  ".join(sorted(found)))
        return CompiledGraph(self, checkpointer, max_steps)

    def to_mermaid(self) -> str:
        lines = ["flowchart TD", f"    {START}([START])", f"    {END}([END])"]
        for source, targets in self.edges.items():
            lines += [f"    {source} --> {target}" for target in targets]
        for source, (_, routes) in self.routers.items():
            lines += [f"    {source} -- {label} --> {target}" for label, target in routes.items()]
        return "\n".join(lines)


class CompiledGraph(Generic[S]):
    def __init__(self, graph: StateGraph[S], checkpointer: SqliteCheckpointer, max_steps: int):
        self.graph = graph
        self.checkpointer = checkpointer
        self.max_steps = max_steps

    # ---- public API -------------------------------------------------------------------
    def invoke(self, values: dict | None, thread_id: str) -> RunResult[S]:
        """Start a new run with values, or with values=None continue a run that crashed."""
        latest = self.checkpointer.latest(thread_id)
        if values is None:
            if latest is None or latest.status != "running":
                raise ThreadStateError(f"thread {thread_id!r} has no unfinished run to continue")
            return self._run(thread_id, self._load(latest), latest.next_node, latest.seq)
        if latest is not None and latest.status != "done":
            raise ThreadStateError(f"thread {thread_id!r} is {latest.status}; "
                                   + ("call resume()" if latest.status == "interrupted" else "call invoke(None)"))
        state = self.graph.schema.model_validate(values)
        first = self._route(START, state)
        seq = 0 if latest is None else latest.seq + 1
        self.checkpointer.save(thread_id, seq, START, first, "running", state.model_dump_json())
        return self._run(thread_id, state, first, seq)

    def resume(self, thread_id: str, value: Any) -> RunResult[S]:
        """Give the person's answer to the node that called interrupt(), and continue."""
        latest = self.checkpointer.latest(thread_id)
        if latest is None or latest.status != "interrupted":
            raise ThreadStateError(f"thread {thread_id!r} is not waiting for an answer")
        return self._run(thread_id, self._load(latest), latest.next_node, latest.seq, _ResumeSlot(value))

    def get_state(self, thread_id: str) -> S | None:
        latest = self.checkpointer.latest(thread_id)
        return None if latest is None else self._load(latest)

    # ---- the loop ---------------------------------------------------------------------
    def _run(self, thread_id: str, state: S, node: str, seq: int, slot: _ResumeSlot | None = None) -> RunResult[S]:
        steps: list[str] = []
        while node != END:
            if len(steps) >= self.max_steps:
                raise StepLimitExceeded(f"more than {self.max_steps} steps in thread {thread_id!r}; last node {node!r}")
            token = _RESUME.set(slot)
            try:
                update = self.graph.nodes[node](state.model_copy(deep=True))
            except _Interrupted as stop:
                seq += 1
                self.checkpointer.save(thread_id, seq, node, node, "interrupted", state.model_dump_json(), stop.payload)
                return RunResult(thread_id, "interrupted", state, stop.payload, steps)
            finally:
                _RESUME.reset(token)
            slot = None                                   # only the first node gets the answer
            state = self._merge(node, state, update)
            next_node = self._route(node, state)
            seq += 1
            self.checkpointer.save(thread_id, seq, node, next_node,
                                   "done" if next_node == END else "running", state.model_dump_json())
            steps.append(node)
            node = next_node
        return RunResult(thread_id, "done", state, None, steps)

    def _merge(self, node: str, state: S, update: dict | None) -> S:
        if update is None:
            return state
        if not isinstance(update, dict):
            raise NodeUpdateError(f"node {node!r} returned {type(update).__name__}, not a dict")
        unknown = sorted(set(update) - set(self.graph.schema.model_fields))
        if unknown:
            raise NodeUpdateError(f"node {node!r} wrote unknown fields: {unknown}")
        values = state.model_dump()
        for key, new in update.items():
            reducer = self.graph.reducers.get(key)
            values[key] = reducer(values[key], new) if reducer else new
        try:
            return self.graph.schema.model_validate(values)
        except ValidationError as error:
            raise NodeUpdateError(f"node {node!r} wrote an invalid state:\n{error}") from None

    def _route(self, node: str, state: S) -> str:
        if node in self.graph.routers:
            router, routes = self.graph.routers[node]
            label = router(state)
            if label not in routes:
                raise RoutingError(f"router of {node!r} returned {label!r}; allowed: {sorted(routes)}")
            return routes[label]
        return self.graph.edges[node][0]

    def _load(self, checkpoint) -> S:
        return self.graph.schema.model_validate_json(checkpoint.state_json)
