"""Example 21: durable human-in-the-loop. Workflows that wait for a person, in SQLite."""
from pathlib import Path

from agent.guarded_agent import HERE
from agent.tools import build_tools
from guards.safe_files import SafeFolder
from guards.tool_policy import ToolPolicy
from . import crash
from .desk import DeskReply, DurableDesk
from .shop_db import SqliteShop
from .state import TurnState
from .store import Approval, DecisionRefused, LeaseLost, WorkflowStore


def build_durable_desk(llm, store: WorkflowStore, shop, staff_id: str, refund_limit: int = 5000,
                       attachments: Path | None = None, canary: str = "") -> DurableDesk:
    """The composition root (like example 18's build_desk), for the durable desk."""
    policy = ToolPolicy(build_tools(shop, SafeFolder(attachments or HERE / "attachments"), HERE / "policies",
                                    refund_limit))
    return DurableDesk(llm, policy, store, staff_id, canary=canary)


__all__ = ["crash", "Approval", "DecisionRefused", "LeaseLost", "DeskReply", "DurableDesk", "SqliteShop", "TurnState", "WorkflowStore",
           "build_durable_desk"]
