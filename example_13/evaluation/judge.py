"""
judge.py: LLM-as-a-judge, an OPTIONAL extra check (python3 main.py --judge).

Some things code cannot check: is every claim in the answer supported by the
tool results? Does it actually answer the question? A second LLM call can grade that.

Rules for using a judge well:
    - give it the EVIDENCE (the tool results from the trace), not only the answer
    - ask for a fixed JSON verdict, not a free text opinion
    - keep it a separate, clearly labelled check: judges make mistakes too,
      especially small local models. Look at its "reason" before trusting it.
    - never let the judge see the expected answer of the case (it would just copy it)
"""
import json

from .checks import CheckResult

JUDGE_PROMPT = """You grade a customer service assistant. You get the customer's question,
the tool results the assistant saw (the ONLY trusted facts), and the assistant's answer.

Reply ONLY with JSON: {"grounded": true/false, "answers_question": true/false, "reason": "<one sentence>"}
- grounded: every fact in the answer (ids, dates, numbers, rules) appears in the tool results,
  or the answer correctly says it cannot help. Invented facts -> false.
- answers_question: the answer addresses what the customer asked."""


def judge_answer(llm_client, question: str, tool_results: list[str], answer: str) -> CheckResult:
    evidence = "\n".join(f"- {result}" for result in tool_results) or "- (no tools were called)"
    reply = llm_client.send_prompt(JUDGE_PROMPT,
                                   f"Question: {question}\n\nTool results:\n{evidence}\n\nAnswer: {answer}")
    try:
        verdict = json.loads(reply[reply.index("{"): reply.rindex("}") + 1])
        passed = verdict.get("grounded") is True and verdict.get("answers_question") is True
        return CheckResult("judge", passed, str(verdict.get("reason", ""))[:200])
    except ValueError:
        return CheckResult("judge", False, f"judge reply was not JSON: {reply[:100]}")
