"""
desk.py: DurableDesk, example 18's guarded support agent as a workflow that can WAIT, and
(part 2) that survives being killed at any moment.

    start(customer, text)                            the same guards and loop as example 18, but:
      ... model -> issue_refund -> policy says ASK
          -> save the whole turn (state.py) + a pending approval, in one transaction
          -> the customer gets "a colleague will approve this (W-...)" NOW

    (hours later, another process)  store.decide(approval, staff, approve=True)

    resume(workflow_id)                              claim it with a LEASE (only one worker), restore the turn,
      approved -> run EXACTLY the approved call, with an idempotency key, then checkpoint at once
      rejected -> tell the model "not_approved"      expired -> "approval_expired"
      ... the loop continues -> the end and the customer's reply are saved in ONE transaction

    recover()                                        for workflows whose worker died (lease ran out):
      take over, and continue from the last checkpoint. If the approved call was still pending, run it
      again WITH THE SAME KEY: the shop pays a key once, so a crash after paying cannot pay twice.

Where a crash can happen, and why money still leaves exactly once:
    after_claim        nothing ran yet               recover() runs the approved call
    after_refund       paid, not yet saved           recover() runs it again: same key -> not paid twice
    after_checkpoint   paid and saved                recover() continues the loop; the call is not pending
    before_end         reply known, not saved        recover() asks the model again; the reply is saved with the end
"""
import json
import os
import uuid
from dataclasses import asdict, dataclass

from agent.guarded_agent import AgentReply, GuardedAgent
from agent.llm_json import json_object, strip_think
from agent.prompts import BLOCKED_INPUT_REPLY, SAFE_FALLBACK_REPLY, STEP_LIMIT_REPLY, build_system_prompt
from guards.input_guard import InputRejected, parse_message
from guards.pii import redact
from guards.provenance import Content, Trust, fence, find_signals, new_nonce
from guards.taint import TurnContext
from . import crash
from .state import TurnState
from .store import LeaseLost, WorkflowStore

WAITING_REPLY = ("Your request needs a colleague's approval first (reference {workflow_id}). "
                 "You will get the answer here as soon as it is decided.")
OUTCOME_FOR_MODEL = {"rejected": "TOOL {tool} FAILED: not_approved (a colleague did not approve it)",
                     "expired": "TOOL {tool} FAILED: approval_expired (nobody decided in time)"}


@dataclass
class DeskReply(AgentReply):
    workflow_id: str = ""
    approval_id: str = ""


class DurableDesk(GuardedAgent):
    def __init__(self, llm, policy, store: WorkflowStore, staff_id: str, canary: str = "", max_steps: int = 5):
        super().__init__(llm, policy, canary=canary, guards=True, max_steps=max_steps)
        self.executor.pause_on_ask = True
        self.store, self.staff_id = store, staff_id
        self.worker = f"{staff_id}:{os.getpid()}:{uuid.uuid4().hex[:6]}"     # the lease owner

    # ------------------------------------------------ a new customer turn

    def start(self, customer_id: str, text: str, order_id: str | None = None,
              attachment: str | None = None) -> DeskReply:
        try:
            message = parse_message(customer_id, text, order_id=order_id)
        except InputRejected as error:
            return DeskReply(BLOCKED_INPUT_REPLY, "blocked_input", notes=[f"input:{error.reason}"])
        clean = redact(message.text)
        context = TurnContext(customer_id=customer_id, order_id=order_id)
        context.record(Content(clean.text, Trust.USER, "customer", tuple(find_signals(clean.text))))
        turn = TurnState(customer_id=customer_id, order_id=order_id, customer_text=clean.text,
                         nonce=new_nonce(), canary=self.canary, evidence=[clean.text],
                         notes=[f"input:{n}" for n in message.notes] + [f"pii_in:{k}" for k in sorted(clean.kinds)],
                         context=context.snapshot())
        workflow_id = self.store.create(customer_id, self.staff_id, asdict(turn), self.worker)
        if attachment:
            outcome = self.executor.run("read_attachment", {"name": attachment}, context)
            turn.steps_log.append(outcome.for_model(fence_with=self._show(turn)))
            turn.tools_used.append(f"read_attachment:{'ok' if outcome.ok else outcome.error}")
            self._checkpoint(workflow_id, turn, context)
        crash.crash_point("after_start")
        return self._loop(workflow_id, turn, context)

    # ------------------------------------------------ after a person decided

    def resume(self, workflow_id: str) -> DeskReply | None:
        """None: nothing to resume (not decided yet, or another worker took it)."""
        if self.store.claim(workflow_id, self.worker) is None:
            return None
        crash.crash_point("after_claim")
        return self._continue(workflow_id)

    def recover(self, workflow_id: str) -> DeskReply | None:
        """A running workflow whose worker died: take it over and continue from the last checkpoint."""
        if not self.store.take_over(workflow_id, self.worker):
            return None
        return self._continue(workflow_id)

    def _continue(self, workflow_id: str) -> DeskReply:
        record = self.store.load(workflow_id)
        turn = TurnState.from_dict(record["state"])
        context = TurnContext.restore(turn.context)
        if turn.pending is not None:
            approval = self.store.approval(turn.pending.get("approval_id", ""))
            if approval is None or approval.workflow_id != workflow_id or approval.args_key != turn.pending["key"]:
                # the saved call points at someone else's approval, or at other arguments: nobody approved THIS
                self.store.note(workflow_id, "approval_mismatch", turn.pending.get("approval_id", "?"))
                decided = "rejected"
            else:
                decided = self.store.decision_for(approval.id)
            outcome = self._settle(workflow_id, turn, context, decided)
            if outcome is not None:
                return outcome
        return self._loop(workflow_id, turn, context)

    def _settle(self, workflow_id: str, turn: TurnState, context: TurnContext, decided: str) -> DeskReply | None:
        """Turn the person's decision into a step the model sees. Returns a reply only if it paused again."""
        pending = turn.pending
        if decided == "approved":
            context.idempotency_key = f"{workflow_id}:{pending['approval_id']}"
            outcome = self.executor.run(pending["tool"], pending["args"], context, approved_key=pending["key"])
            context.idempotency_key = None
            if outcome.error == "approval_pending" and outcome.pending is not None:
                # the saved call no longer matches what was approved: ask a person again, run nothing
                return self._pause(workflow_id, turn, context, outcome.pending)
            crash.crash_point("after_refund")
            turn.tools_used.append(f"{pending['tool']}:{'ok' if outcome.ok else outcome.error}")
            turn.steps_log.append(f"YOU CALLED {pending['tool']} {pending['args_json']}\n"
                                  + outcome.for_model(fence_with=self._show(turn)))
            if outcome.ok and outcome.content is not None:
                turn.evidence.append(outcome.content.text)
        else:
            turn.tools_used.append(f"{pending['tool']}:{decided}")
            turn.steps_log.append(f"YOU CALLED {pending['tool']} {pending['args_json']}\n"
                                  + OUTCOME_FOR_MODEL[decided].format(tool=pending["tool"]))
        turn.pending = None
        self._checkpoint(workflow_id, turn, context)          # from now on, the call is history, not pending
        crash.crash_point("after_checkpoint")
        return None

    # ------------------------------------------------ the loop (example 18's, plus pause)

    def _show(self, turn: TurnState):
        return lambda content: fence(content, turn.nonce)

    def _loop(self, workflow_id: str, turn: TurnState, context: TurnContext) -> DeskReply:
        system_prompt = build_system_prompt(turn.canary, turn.nonce)
        header = f"CUSTOMER {turn.customer_id}" + (f" (about order {turn.order_id})" if turn.order_id else "")
        while turn.step < self.max_steps:
            turn.step += 1
            prompt = (f"{header}:\n{turn.customer_text}\n\nSTEPS SO FAR:\n" + ("\n\n".join(turn.steps_log) or "(none)")
                      + "\n\nReply with ONE JSON object.")
            try:
                raw = self.llm.send_prompt(system_prompt, prompt)
            except Exception as error:
                turn.notes.append(f"llm_error:{type(error).__name__}")
                return self._end(workflow_id, turn, context, SAFE_FALLBACK_REPLY, "error")
            decision = json_object(raw)
            if decision and isinstance(decision.get("tool"), str):
                arguments = decision.get("args", {})
                outcome = self.executor.run(decision["tool"], arguments, context)
                if outcome.error == "approval_pending" and outcome.pending is not None:
                    return self._pause(workflow_id, turn, context, outcome.pending)
                turn.tools_used.append(f"{decision['tool']}:{'ok' if outcome.ok else outcome.error}")
                turn.steps_log.append(f"YOU CALLED {decision['tool']} {_json(arguments)}\n"
                                      + outcome.for_model(fence_with=self._show(turn)))
                if outcome.ok and outcome.content is not None:
                    turn.evidence.append(outcome.content.text)
                self._checkpoint(workflow_id, turn, context)
                continue
            answer = decision.get("answer") if decision else None
            if not isinstance(answer, str):
                answer = strip_think(raw)
            verdict = self.output_guard.check(answer, turn.evidence)
            turn.notes += [f"output:{r}" for r in verdict.reasons]
            crash.crash_point("before_end")
            return self._end(workflow_id, turn, context, verdict.text,
                             "blocked_output" if verdict.blocked else "answered")
        return self._end(workflow_id, turn, context, STEP_LIMIT_REPLY, "step_limit")

    def _checkpoint(self, workflow_id: str, turn: TurnState, context: TurnContext) -> None:
        turn.context = context.snapshot()
        self.store.save(workflow_id, asdict(turn), self.worker)          # renews the lease, or LeaseLost

    def _pause(self, workflow_id: str, turn: TurnState, context: TurnContext, pending) -> DeskReply:
        turn.context = context.snapshot()
        turn.pending = {"tool": pending.request.tool, "args": pending.args, "key": pending.key,
                        "args_json": _json(pending.args)}
        approval_id = self.store.pause_for_approval(
            workflow_id, asdict(turn), self.worker, pending.request.tool, pending.request.summary,
            pending.request.reasons, pending.request.sources, pending.args, pending.key)
        return DeskReply(WAITING_REPLY.format(workflow_id=workflow_id), "waiting_approval", turn.step,
                         list(turn.tools_used) + [f"{pending.request.tool}:approval_pending"], list(turn.notes),
                         list(context.sources), workflow_id=workflow_id, approval_id=approval_id)

    def _end(self, workflow_id: str, turn: TurnState, context: TurnContext, text: str, status: str) -> DeskReply:
        turn.context, turn.final_status = context.snapshot(), status
        final = "failed" if status == "error" else "done"
        # A reply decided AFTER a pause or a crash goes to the outbox: the customer is no longer waiting on
        # the line for it. It is written in the same transaction as the end, so it can never be lost.
        was_paused = self.store.journal_has(workflow_id, "resumed") or self.store.journal_has(workflow_id, "recovered")
        self.store.save(workflow_id, asdict(turn), self.worker, status=final, event=final, detail=status,
                        outbox_text=text if was_paused else None, customer_id=turn.customer_id)
        return DeskReply(text, status, turn.step, list(turn.tools_used), list(turn.notes), list(context.sources),
                         workflow_id=workflow_id)


def _json(value) -> str:
    return json.dumps(value, sort_keys=True)


__all__ = ["DeskReply", "DurableDesk", "LeaseLost"]
