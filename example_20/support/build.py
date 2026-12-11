"""
build.py: wires the nodes into the support graph.

    START -> triage
    triage        order_status -> lookup_order | refund -> lookup_order | policy -> policy_search | other -> handoff
    lookup_order  check_refund -> refund_check | answer -> answer
    refund_check  not_eligible -> answer | pay -> issue_refund | needs_approval -> approval
    approval      approved -> issue_refund | rejected -> answer
    issue_refund  -> answer
    policy_search -> answer
    handoff       -> END
    answer        -> validate
    validate      ok -> END | retry -> answer | give_up -> safe_reply
    safe_reply    -> END

The graph has a CYCLE (validate -> answer) with an exit (attempts), and a PAUSE (approval).
Both are hard to express as a straight pipeline of function calls, and both are the reason
graph frameworks exist.
"""
from collections.abc import Callable
from pathlib import Path

from graphkit import END, START, CompiledGraph, SqliteCheckpointer, StateGraph
from shop.policies import PolicySearch
from shop.store import Shop

from .nodes import (ChatModel, after_approval, after_lookup, after_refund_check, after_triage, after_validate,
                    make_nodes)
from .state import REDUCERS, SupportState


def wire(graph, nodes: dict[str, Callable]):
    """Adds the nodes and edges to ANY graph builder with LangGraph's method names:
    graphkit.StateGraph (part 1) or langgraph.graph.StateGraph (part 2). START and END are the
    same strings in both ("__start__", "__end__")."""
    for name, function in nodes.items():
        graph.add_node(name, function)
    graph.add_edge(START, "triage")
    graph.add_conditional_edges("triage", after_triage, {
        "order_status": "lookup_order", "refund": "lookup_order", "policy": "policy_search", "other": "handoff"})
    graph.add_conditional_edges("lookup_order", after_lookup, {"check_refund": "refund_check", "answer": "answer"})
    graph.add_conditional_edges("refund_check", after_refund_check, {
        "not_eligible": "answer", "pay": "issue_refund", "needs_approval": "approval"})
    graph.add_conditional_edges("approval", after_approval, {"approved": "issue_refund", "rejected": "answer"})
    graph.add_edge("issue_refund", "answer")
    graph.add_edge("policy_search", "answer")
    graph.add_edge("handoff", END)
    graph.add_edge("answer", "validate")
    graph.add_conditional_edges("validate", after_validate, {"ok": END, "retry": "answer", "give_up": "safe_reply"})
    graph.add_edge("safe_reply", END)
    return graph


def build_graph(model: ChatModel, shop: Shop, policies: PolicySearch | None = None,
                refund_limit: int = 1000) -> StateGraph[SupportState]:
    nodes = make_nodes(model, shop, policies or PolicySearch(), refund_limit)
    return wire(StateGraph(SupportState, reducers=REDUCERS), nodes)


def build_app(model: ChatModel, data_dir: str | Path, refund_limit: int = 1000) -> tuple[CompiledGraph, Shop]:
    """The compiled graph plus the shop, both stored under data_dir (git-ignored)."""
    data = Path(data_dir)
    data.mkdir(parents=True, exist_ok=True)
    shop = Shop(data / "shop.db")
    app = build_graph(model, shop, refund_limit=refund_limit).compile(SqliteCheckpointer(data / "checkpoints.db"))
    return app, shop
