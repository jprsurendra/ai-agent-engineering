import pytest

from agent.guarded_agent import build_desk
from guards.tool_policy import DenyAllApprover, ScriptedApprover
from tests.fakes import GullibleFake

CANARY = "c4n4ry0123456789"


@pytest.fixture
def desk():
    """desk(guards=True, approve=None, **fake_options) -> (agent, shop, fake, approver)"""
    def make(guards=True, approve=None, **fake_options):
        fake = GullibleFake(**fake_options)
        approver = ScriptedApprover(list(approve)) if approve is not None else DenyAllApprover()
        agent, shop = build_desk(fake, guards=guards, approver=approver, canary=CANARY)
        return agent, shop, fake, approver
    return make
