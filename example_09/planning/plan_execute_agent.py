"""
plan_execute_agent.py: PLAN first, then EXECUTE step by step, RE-PLAN when a step fails.

    question
       │
       ▼
    Planner ──► plan: [step 1, step 2, step 3, step 4]
                        │
                        ▼
    StepExecutor runs step 1 ──► OK ──► step 2 ──► FAILED ("no hotel under Rs. 1000;
                                                          cheapest is Rs. 1400")
                                                     │
                                                     ▼
    Replanner ──► NEW plan for the remaining work, using what was learnt
                        │
                        ▼
    StepExecutor runs the new steps ──► ... ──► ReportWriter writes the final answer

COMPARED TO EXAMPLE 03 (MultiStepAgent)
    Example 03 decided only the NEXT step, each round. That adapts well, but the LLM
    never has an overview, and on long tasks it can wander.
    Here the LLM thinks about the WHOLE task first. You can show the plan to a user
    before running it, count its steps, and see exactly where it went wrong.
    Re-planning brings back the adaptability when reality does not match the plan.

SAFETY LIMITS (the code, not the LLM, guarantees the run ends)
    max_replans      : at most N new plans after failures
    max_total_steps  : at most N executed steps over all plans
"""
from llm import LLMClient
from tools import ToolRegistry
from .models import StepRecord
from .planner import PlanningFailed, Planner, Replanner
from .prompts import REPORT_WRITER_PROMPT
from .step_executor import StepExecutor


class PlanExecuteResult:
    def __init__(self, question: str):
        self.question = question
        self.plans: list[list[str]] = []      # every plan made, in order (first plan + re-plans)
        self.records: list[StepRecord] = []   # every executed step, in order
        self.answer = ""
        self.stop_reason = ""                 # "completed", "max_replans", "max_total_steps", "planning_failed"


class PlanExecuteAgent:
    def __init__(self, llm_client: LLMClient, tool_registry: ToolRegistry,
                 max_replans: int = 2, max_total_steps: int = 10):
        self.llm_client = llm_client
        self.planner = Planner(llm_client, tool_registry)
        self.replanner = Replanner(llm_client, tool_registry)
        self.executor = StepExecutor(llm_client, tool_registry)
        self.max_replans = max_replans
        self.max_total_steps = max_total_steps

    def run(self, question: str) -> PlanExecuteResult:
        result = PlanExecuteResult(question)
        replans_used = 0

        try:
            plan = self.planner.make_plan(question)
        except PlanningFailed as error:
            result.stop_reason = "planning_failed"
            result.answer = f"Sorry, I could not make a plan for this request ({error})."
            return result
        self.show_plan("PLAN", plan.steps)
        result.plans.append(plan.steps)

        steps_to_run = list(plan.steps)
        while steps_to_run:
            if len(result.records) >= self.max_total_steps:
                result.stop_reason = "max_total_steps"
                print(f"   stopping: reached {self.max_total_steps} executed steps")
                break

            step = steps_to_run.pop(0)
            record = self.executor.execute(step, result.records)
            result.records.append(record)
            print(f"   [{'OK' if record.succeeded else 'FAILED':>6}] {step}")
            print(f"            {record.tool}({record.arguments}) -> {record.result}")

            if record.succeeded:
                continue

            # A step failed: the rest of the plan was built on a wrong assumption.
            if replans_used >= self.max_replans:
                result.stop_reason = "max_replans"
                print(f"   stopping: already re-planned {self.max_replans} time(s)")
                break
            replans_used += 1
            try:
                new_plan = self.replanner.make_plan(question, result.records)
            except PlanningFailed:
                result.stop_reason = "planning_failed"
                break
            self.show_plan(f"RE-PLAN {replans_used}", new_plan.steps)
            result.plans.append(new_plan.steps)
            steps_to_run = list(new_plan.steps)
        else:
            result.stop_reason = "completed"

        result.answer = self.write_report(question, result)
        return result

    def write_report(self, question: str, result: PlanExecuteResult) -> str:
        notes = "\n".join(record.as_note(number) for number, record in enumerate(result.records, start=1))
        if result.stop_reason != "completed":
            notes += f"\n(The work stopped early: {result.stop_reason}. Say what could not be done.)"
        return self.llm_client.send_prompt(REPORT_WRITER_PROMPT.format(notes=notes), question, temperature=0.3)

    @staticmethod
    def show_plan(title: str, steps: list[str]):
        print(f"   {title}:")
        for number, step in enumerate(steps, start=1):
            print(f"      {number}. {step}")
