"""
prompt_suggester.py: ask an LLM to PROPOSE a better prompt from the error analysis.  (--suggest)

The LLM writes a new variant folder. It is NOT used automatically:
    1. read it (experiments/variants/suggested_<time>/prompt.txt)
    2. edit or delete it
    3. run it like any other variant: python3 main.py --variant v0_baseline --variant suggested_...

Guard rails:
    - the suggester sees failure TYPES and check details from the DEV split only, never the test split,
      so the test split stays a fair judge
    - the result must keep the <<TOOL_MENU>> marker and stay under 6000 characters
    - it must not contain the expected answers of cases (we check for the case ids, a cheap leak test)
"""
from datetime import datetime
from pathlib import Path

from .error_analysis import Failure, format_analysis
from .variant import VARIANTS_FOLDER, Variant, validate_prompt

SUGGEST_PROMPT = """You improve the system prompt of a customer service agent.
You get the current prompt and an analysis of the agent's failures on a test set.

Write an improved prompt that fixes the most common failure types with GENERAL rules.
- Do not mention specific test questions, order ids or expected numbers.
- Keep the lines <<SERVER_NAME>> and <<TOOL_MENU>> exactly as they are.
- Keep the JSON reply format of the current prompt.
- Keep it short: at most 25 lines.
Reply with the new prompt text only, no explanations, no code fences."""


def suggest_variant(llm_client, base: Variant, failures: list[Failure], folder: Path = VARIANTS_FOLDER) -> Path:
    details = "\n".join(f"- {f.failure_type}: {f.detail}" for f in failures[:20])
    reply = llm_client.send_prompt(
        SUGGEST_PROMPT,
        f"CURRENT PROMPT:\n{base.prompt_text}\n\nFAILURE ANALYSIS:\n{format_analysis(failures)}\n\nDETAILS:\n{details}",
        temperature=0.4)
    prompt_text = reply.strip().removeprefix("```").removesuffix("```").strip()
    validate_prompt(prompt_text)
    leaked = sorted({f.case_id for f in failures if f.case_id in prompt_text})
    if leaked:
        raise ValueError(f"the suggestion mentions case ids {leaked}; not saved")

    target = folder / f"suggested_{datetime.now():%Y%m%d_%H%M%S}"
    target.mkdir(parents=True)
    (target / "prompt.txt").write_text(prompt_text + "\n", encoding="utf-8")
    (target / "variant.json").write_text(
        '{"description": "LLM suggestion based on ' + base.name + '. REVIEW before trusting it."}\n',
        encoding="utf-8")
    return target
