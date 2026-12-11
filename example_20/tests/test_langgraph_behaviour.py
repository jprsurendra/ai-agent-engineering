"""
What LangGraph itself does, MEASURED on langgraph 1.2.25 (the version in requirements-langgraph.txt).

These tests pin plain LangGraph behaviour, without our adapter. They are the evidence for the
comparison table in the README. If an upgrade changes one of them, the failing test tells you
which assumption in lg_support/app.py to look at again.
"""
import operator
import sqlite3
from typing import Annotated

import pytest
from pydantic import BaseModel

pytest.importorskip("langgraph")
pytestmark = pytest.mark.langgraph

from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: E402
from langgraph.errors import GraphRecursionError  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.types import Command, interrupt  # noqa: E402

from graphkit import ThreadStateError  # noqa: E402


class S(BaseModel):
    n: int = 0
    log: Annotated[list[str], operator.add] = []
    answer: str | None = None


@pytest.fixture
def saver():
    connection = sqlite3.connect(":memory:", check_same_thread=False)
    yield SqliteSaver(connection)
    connection.close()


def cfg(thread: str) -> dict:
    return {"configurable": {"thread_id": thread}}


def one_node(function) -> StateGraph:
    graph = StateGraph(S)
    graph.add_node("node", function)
    graph.add_edge(START, "node")
    graph.add_edge("node", END)
    return graph


def test_node_output_is_not_validated():
    assert one_node(lambda s: {"n": "many"}).compile().invoke({})["n"] == "many"     # graphkit: NodeUpdateError


def test_unknown_keys_in_node_output_are_dropped_silently():
    result = one_node(lambda s: {"nn": 1, "n": 5}).compile().invoke({})
    assert result["n"] == 5 and "nn" not in result                                     # graphkit: NodeUpdateError


def test_node_mutation_does_not_leak():
    def sneaky(state):
        state.log.append("x")
    graph = StateGraph(S)
    graph.add_node("sneaky", sneaky)
    graph.add_node("after", lambda s: {"answer": str(s.log)})
    graph.add_edge(START, "sneaky")
    graph.add_edge("sneaky", "after")
    graph.add_edge("after", END)
    assert graph.compile().invoke({"log": []})["answer"] == "[]"                       # same as graphkit


def test_compile_accepts_what_graphkit_refuses():
    graph = StateGraph(S)
    for name in ("a", "lost", "x", "y"):
        graph.add_node(name, lambda s: None)
    graph.add_edge(START, "a")                       # "a" has no way out: the run just ends there
    graph.add_edge("lost", END)                      # "lost" can never run
    graph.add_edge("x", "y")
    graph.add_edge("y", "x")                         # x <-> y can never reach END
    graph.compile()                                  # no error


def test_compile_refuses_an_unknown_target():
    graph = StateGraph(S)
    graph.add_node("a", lambda s: None)
    graph.add_edge(START, "a")
    graph.add_edge("a", "nowhere")
    with pytest.raises(ValueError, match="unknown node"):
        graph.compile()


def test_undeclared_router_label_is_a_bare_key_error():
    graph = StateGraph(S)
    graph.add_node("a", lambda s: None)
    graph.add_edge(START, "a")
    graph.add_conditional_edges("a", lambda s: "maybe", {"yes": END, "no": END})
    with pytest.raises(KeyError):
        graph.compile().invoke({})


def test_loop_stops_at_recursion_limit():
    graph = StateGraph(S)
    graph.add_node("spin", lambda s: {"n": s.n + 1})
    graph.add_edge(START, "spin")
    graph.add_conditional_edges("spin", lambda s: "again", {"again": "spin", "stop": END})
    with pytest.raises(GraphRecursionError):
        graph.compile().invoke({}, {"recursion_limit": 5})


def ask_app(saver, calls: list):
    def ask(state):
        calls.append(1)                              # code above interrupt() runs again on resume
        return {"answer": interrupt({"q": "go?"})}
    return one_node(ask).compile(checkpointer=saver)


def test_interrupt_reruns_the_node_like_graphkit(saver):
    calls: list = []
    app = ask_app(saver, calls)
    first = app.invoke({}, cfg("t"))
    assert first["__interrupt__"][0].value == {"q": "go?"}
    assert app.invoke(Command(resume="yes"), cfg("t"))["answer"] == "yes"
    assert len(calls) == 2


def test_resume_when_nothing_waits_does_nothing(saver):
    app = ask_app(saver, [])
    app.invoke({}, cfg("t"))
    app.invoke(Command(resume="yes"), cfg("t"))
    assert app.invoke(Command(resume="other"), cfg("t"))["answer"] == "yes"            # no error, no change


def test_new_input_on_a_waiting_thread_is_merged_into_it(saver):
    app = ask_app(saver, [])
    app.invoke({"log": ["first ticket"]}, cfg("t"))
    app.invoke({"log": ["second ticket"]}, cfg("t"))
    snapshot = app.get_state(cfg("t"))
    assert snapshot.values["log"] == ["first ticket", "second ticket"] and snapshot.interrupts


def test_new_input_on_a_finished_thread_keeps_the_old_state(saver):
    graph = one_node(lambda s: {"n": s.n + 1, "log": ["ran"]})
    app = graph.compile(checkpointer=saver)
    app.invoke({"n": 0}, cfg("t"))
    second = app.invoke({"answer": "new ticket"}, cfg("t"))
    assert second == {"n": 2, "log": ["ran", "ran"], "answer": "new ticket"}            # graphkit: a fresh state


def test_a_failing_resume_value_is_saved_and_replayed(saver):
    app = one_node(lambda s: {"n": int(interrupt("number"))}).compile(checkpointer=saver)
    app.invoke({}, cfg("t"))
    with pytest.raises(ValueError):
        app.invoke(Command(resume="seven"), cfg("t"))
    with pytest.raises(ValueError, match="'seven'"):
        app.invoke(Command(resume="7"), cfg("t"))          # the GOOD answer replays the bad one
    app.update_state(cfg("t"), None)                        # the way out: a new checkpoint
    assert app.invoke(Command(resume="7"), cfg("t"))["n"] == 7


# ---- the adapter closes these gaps for the support graph ----------------------------------
@pytest.fixture
def adapter(tmp_path):
    from datetime import date

    from lg_support.app import build_lg_app
    from support.fake_model import ScriptedModel
    app, shop = build_lg_app(ScriptedModel(), tmp_path)
    ticket = {"ticket_id": "T1", "customer_id": "C1042", "today": date(2026, 12, 8)}
    yield app, shop, ticket
    app.close()


def test_adapter_refuses_what_langgraph_allows(adapter):
    app, shop, ticket = adapter
    with pytest.raises(ThreadStateError):
        app.resume("T1", {"decision": "approve", "reviewer": "Meera", "amount": 1})     # nothing waits
    app.invoke({**ticket, "message": "Please refund ORD-100001"}, "T1")
    with pytest.raises(ThreadStateError):
        app.invoke({**ticket, "message": "Where is ORD-100003?"}, "T1")                 # would be merged
    with pytest.raises(ValueError):
        app.resume("T1", {"decision": "approve", "reviewer": "Meera", "amount": "lots"})
    done = app.resume("T1", {"decision": "approve", "reviewer": "Meera", "amount": 2499})  # not stuck
    assert done.status == "done" and shop.paid() == [("ORD-100001", 2499)]
    with pytest.raises(ThreadStateError, match="already holds a ticket"):
        app.invoke({**ticket, "message": "Where is ORD-100003?"}, "T1")                 # would keep old facts
