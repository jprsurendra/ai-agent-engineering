"""The hand-built engine on small graphs: every promise in graphkit/engine.py is a test here."""
import operator

import pytest
from pydantic import BaseModel

from graphkit import (END, START, ConcurrentRunError, GraphError, NodeUpdateError, RoutingError, SqliteCheckpointer,
                      StateGraph, StepLimitExceeded, ThreadStateError, interrupt)


class Counter(BaseModel):
    n: int = 0
    log: list[str] = []
    answer: str | None = None


def two_steps() -> StateGraph:
    graph = StateGraph(Counter, reducers={"log": operator.add})
    graph.add_node("a", lambda s: {"n": s.n + 1, "log": ["a"]})
    graph.add_node("b", lambda s: {"n": s.n + 10, "log": ["b"]})
    graph.add_edge(START, "a").add_edge("a", "b").add_edge("b", END)
    return graph


@pytest.fixture
def saver(tmp_path):
    return SqliteCheckpointer(tmp_path / "cp.db")


def test_runs_in_order_and_reducer_adds(saver):
    result = two_steps().compile(saver).invoke({"n": 0}, "t")
    assert result.status == "done" and result.steps == ["a", "b"]
    assert result.state.n == 11 and result.state.log == ["a", "b"]
    assert [(c.after_node, c.next_node, c.status) for c in saver.history("t")] == [
        (START, "a", "running"), ("a", "b", "running"), ("b", END, "done")]


def test_compile_finds_every_mistake(saver):
    graph = StateGraph(Counter, reducers={"missing": operator.add})
    graph.add_node("a", lambda s: None).add_node("b", lambda s: None).add_node("lost", lambda s: None)
    graph.add_node("trap", lambda s: None).add_node("x", lambda s: None)
    graph.add_edge(START, "a").add_edge("a", "b").add_edge("a", "x").add_edge("b", "nowhere")
    graph.add_edge("x", "trap").add_edge("trap", "x").add_edge("lost", END)
    with pytest.raises(GraphError) as error:
        graph.compile(saver)
    text = str(error.value)
    for problem in ("reducer for unknown field 'missing'", "'b' -> unknown node 'nowhere'",
                    "node 'a' has 2 ways out", "node 'lost' can never run", "node 'trap' can never reach END"):
        assert problem in text


def test_graph_without_start_edge(saver):
    graph = StateGraph(Counter).add_node("a", lambda s: None).add_edge("a", END)
    with pytest.raises(GraphError, match="START has no edge"):
        graph.compile(saver)


def test_bad_update_fails_at_the_node_and_keeps_the_checkpoint(saver):
    graph = StateGraph(Counter)
    graph.add_node("ok", lambda s: {"n": 1}).add_node("bad", lambda s: {"n": "many"})
    graph.add_edge(START, "ok").add_edge("ok", "bad").add_edge("bad", END)
    app = graph.compile(saver)
    with pytest.raises(NodeUpdateError, match="'bad' wrote an invalid state"):
        app.invoke({}, "t")
    latest = saver.latest("t")
    assert (latest.after_node, latest.next_node, latest.status) == ("ok", "bad", "running")
    graph.nodes["bad"] = lambda s: {"nn": 1}                  # fix the type, make a typo in the name
    with pytest.raises(NodeUpdateError, match=r"unknown fields: \['nn'\]"):
        graph.compile(saver).invoke(None, "t")


def test_router_must_use_a_declared_label(saver):
    graph = StateGraph(Counter).add_node("a", lambda s: None)
    graph.add_edge(START, "a").add_conditional_edges("a", lambda s: "maybe", {"yes": END, "no": END})
    with pytest.raises(RoutingError, match="returned 'maybe'"):
        graph.compile(saver).invoke({}, "t")


def test_a_loop_without_exit_hits_max_steps(saver):
    graph = StateGraph(Counter).add_node("spin", lambda s: {"n": s.n + 1})
    graph.add_edge(START, "spin").add_conditional_edges("spin", lambda s: "again", {"again": "spin", "stop": END})
    with pytest.raises(StepLimitExceeded):
        graph.compile(saver, max_steps=5).invoke({}, "t")
    assert saver.latest("t").seq == 5


def test_node_gets_a_copy_so_mutation_does_not_leak(saver):
    def sneaky(state):
        state.log.append("changed behind the engine's back")
        return None
    graph = StateGraph(Counter).add_node("sneaky", sneaky).add_edge(START, "sneaky").add_edge("sneaky", END)
    assert graph.compile(saver).invoke({"log": []}, "t").state.log == []


def ask_graph(calls: list[str]) -> StateGraph:
    def ask(state):
        calls.append("before interrupt")          # runs AGAIN on resume
        answer = interrupt({"question": "go?"})
        return {"answer": answer}
    graph = StateGraph(Counter).add_node("ask", ask).add_node("after", lambda s: {"n": 1})
    graph.add_edge(START, "ask").add_edge("ask", "after").add_edge("after", END)
    return graph


def test_interrupt_pauses_and_resume_reruns_the_node(saver):
    calls: list[str] = []
    app = ask_graph(calls).compile(saver)
    paused = app.invoke({}, "t")
    assert paused.status == "interrupted" and paused.interrupt == {"question": "go?"}
    assert saver.latest("t").status == "interrupted"
    done = app.resume("t", "yes")
    assert done.status == "done" and done.state.answer == "yes" and done.steps == ["ask", "after"]
    assert calls == ["before interrupt", "before interrupt"]       # measured: code above interrupt() ran twice


def test_resume_after_a_restart_uses_only_the_database(tmp_path):
    ask_graph([]).compile(SqliteCheckpointer(tmp_path / "cp.db")).invoke({}, "t")
    fresh = ask_graph([]).compile(SqliteCheckpointer(tmp_path / "cp.db"))     # a new process, same file
    assert fresh.resume("t", "later").state.answer == "later"


def test_wrong_calls_for_the_thread_are_refused(saver):
    app = ask_graph([]).compile(saver)
    with pytest.raises(ThreadStateError):
        app.resume("t", "yes")                          # nothing is waiting
    app.invoke({}, "t")
    with pytest.raises(ThreadStateError, match="call resume"):
        app.invoke({}, "t")                             # a new run while one waits
    app.resume("t", "yes")
    with pytest.raises(ThreadStateError):
        app.invoke(None, "t")                           # nothing unfinished


def test_a_failed_resume_keeps_the_thread_waiting(saver):
    def strict(state):
        answer = interrupt("number please")
        return {"n": int(answer)}
    graph = StateGraph(Counter).add_node("strict", strict).add_edge(START, "strict").add_edge("strict", END)
    app = graph.compile(saver)
    app.invoke({}, "t")
    with pytest.raises(ValueError):
        app.resume("t", "seven")
    assert saver.latest("t").status == "interrupted"
    assert app.resume("t", "7").state.n == 7


def test_crash_in_a_node_then_continue(saver):
    effects: list[int] = []

    def pay(state):
        effects.append(1)                               # the side effect happens...
        if len(effects) == 1:
            raise RuntimeError("process died")          # ...and then the process dies
        return {"n": 100}
    graph = StateGraph(Counter).add_node("pay", pay).add_edge(START, "pay").add_edge("pay", END)
    app = graph.compile(saver)
    with pytest.raises(RuntimeError):
        app.invoke({}, "t")
    assert saver.latest("t").next_node == "pay"
    assert app.invoke(None, "t").state.n == 100
    assert len(effects) == 2          # measured: the node ran twice. A side effect needs an idempotency key.


def test_same_step_written_twice_is_refused(saver):
    saver.save("t", 0, START, "a", "running", "{}")
    with pytest.raises(ConcurrentRunError):
        saver.save("t", 0, START, "a", "running", "{}")


def test_a_finished_thread_can_start_a_new_run(saver):
    app = two_steps().compile(saver)
    app.invoke({"n": 0}, "t")
    second = app.invoke({"n": 5}, "t")
    assert second.state.n == 16 and saver.latest("t").seq == 5


def test_mermaid_shows_labels():
    graph = StateGraph(Counter).add_node("a", lambda s: None)
    graph.add_edge(START, "a").add_conditional_edges("a", lambda s: "done", {"done": END, "again": "a"})
    text = graph.to_mermaid()
    assert "a -- done --> __end__" in text and "__start__ --> a" in text
