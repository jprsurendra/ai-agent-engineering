"""
Tests for example 14 (experiments). They run WITHOUT Ollama.

Run from inside the example_14 folder:
    python3 -m pytest -q
"""
import json

import anyio
import pytest

from evaluation import CaseRun, CheckResult, load_cases
from experiments import (DescribedToolbox, analyse, classify, format_confirmation, format_leaderboard, load_variant,
                         load_variants, pick_winner, run_variant, suggest_variant, validate_prompt)
from main import GOLDEN_SET
from mcp_client import McpToolbox
from observability import Tracer
from shop_server import server
from tests.fakes import PromptSensitiveFakeLLM


def run_all_variants(split="dev", names=None):
    cases = load_cases(GOLDEN_SET, split=split)

    async def body():
        async with McpToolbox(server) as toolbox:
            return [await run_variant(variant, cases, split, PromptSensitiveFakeLLM(), toolbox, Tracer())
                    for variant in load_variants(names)]
    return anyio.run(body)


# ---------------- Variants ----------------

def test_variants_load_and_prompt_braces_are_safe():
    variants = {variant.name: variant for variant in load_variants()}
    assert {"v0_baseline", "v1_answer_rules", "v2_tool_descriptions", "v3_combined"} <= set(variants)
    template = variants["v0_baseline"].prompt_template()
    rendered = template.format(server_name="shopeasy", tool_menu="- a_tool: ...")
    assert '{"tool": "<tool name>", "arguments": {...}}' in rendered and "- a_tool: ..." in rendered


def test_bad_variants_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="TOOL_MENU"):
        validate_prompt("A prompt without the tool list")
    folder = tmp_path / "broken"
    folder.mkdir()
    (folder / "prompt.txt").write_text("<<TOOL_MENU>>")
    (folder / "variant.json").write_text('{"tool_descriptions": {"get_order_status": ""}}')
    with pytest.raises(ValueError, match="non-empty"):
        load_variant(folder)
    with pytest.raises(ValueError, match="unknown variant"):
        load_variants(["v9_missing"])


def test_described_toolbox_changes_only_the_menu():
    async def body():
        async with McpToolbox(server) as toolbox:
            described = DescribedToolbox(toolbox, {"sales_summary": "NEW TEXT"})
            menu = described.build_tool_menu_for_llm()
            outcome = await described.call_tool("sales_summary", {"days": 30})
            with pytest.raises(ValueError, match="does not have"):
                DescribedToolbox(toolbox, {"sales_sumary": "typo"})
            return menu, outcome
    menu, outcome = anyio.run(body)
    assert '- sales_summary: NEW TEXT | arguments: {"days": integer (required)}' in menu
    assert "- get_order_status: Status and delivery date" in menu          # others unchanged
    assert outcome.ok and "revenue Rs. 184,570" in outcome.text


# ---------------- Splits ----------------

def test_dev_and_test_splits_do_not_overlap():
    dev, test = load_cases(GOLDEN_SET, "dev"), load_cases(GOLDEN_SET, "test")
    assert len(dev) >= 12 and len(test) >= 8
    assert not {case.id for case in dev} & {case.id for case in test}
    assert not {case.question for case in dev} & {case.question for case in test}


# ---------------- Error analysis ----------------

def test_each_run_gets_the_earliest_failure_type():
    run = CaseRun("C03", "orders", 1, checks=[CheckResult("tools_called", False, "missing"),
                                               CheckResult("answer_facts", False, "no fact")])
    assert classify(run).failure_type == "wrong_tool"            # the cause, not the consequence
    run = CaseRun("C09", "multi", 1, checks=[CheckResult("tools_called", True), CheckResult("answer_facts", False, "x")])
    assert classify(run).failure_type == "lost_facts"
    assert classify(CaseRun("C01", "orders", 1, checks=[CheckResult("finished", True)])) is None


# ---------------- The whole experiment ----------------

def test_leaderboard_finds_the_combined_variant_and_explains_the_others():
    results = {result.variant.name: result for result in run_all_variants()}
    rates = {name: result.summary["pass_rate"] for name, result in results.items()}
    assert rates["v3_combined"] == 100.0
    assert rates["v0_baseline"] < rates["v1_answer_rules"] < rates["v3_combined"]
    assert rates["v0_baseline"] < rates["v2_tool_descriptions"] < rates["v3_combined"]
    assert pick_winner(list(results.values())).variant.name == "v3_combined"

    baseline_types = {failure.failure_type for failure in results["v0_baseline"].failures}
    assert baseline_types == {"wrong_tool", "wrong_arguments", "lost_facts"}
    assert {f.failure_type for f in results["v1_answer_rules"].failures} == {"wrong_tool"}       # prompt fixed facts
    assert {f.failure_type for f in results["v2_tool_descriptions"].failures} == {"lost_facts"}  # descriptions fixed tools

    table = format_leaderboard(list(results.values()), "v0_baseline")
    assert table.splitlines()[2].startswith("v3_combined")


def test_winner_is_confirmed_on_held_out_cases():
    baseline, winner = run_all_variants("test", ["v0_baseline", "v3_combined"])
    text, holds = format_confirmation(baseline, winner)
    assert holds and "HOLDS" in text and winner.summary["pass_rate"] == 100.0


def test_confirmation_flags_an_improvement_that_does_not_hold():
    baseline, winner = run_all_variants("test", ["v0_baseline", "v3_combined"])
    winner.summary["pass_rate"] = baseline.summary["pass_rate"]
    assert format_confirmation(baseline, winner)[1] is False


# ---------------- Suggester ----------------

class ReplyLLM:
    def __init__(self, reply):
        self.reply = reply

    def send_prompt(self, *args, **kwargs):
        return self.reply


def test_suggestion_is_saved_as_a_new_variant_for_review(tmp_path):
    base = load_variants(["v0_baseline"])[0]
    failures = analyse(run_all_variants(names=["v0_baseline"])[0].runs)
    path = suggest_variant(ReplyLLM("New rules.\n<<SERVER_NAME>>\n<<TOOL_MENU>>\nAnswer every part."), base,
                           failures, folder=tmp_path)
    assert load_variant(path).prompt_text.startswith("New rules.")
    assert "REVIEW" in json.loads((path / "variant.json").read_text())["description"]


def test_suggestion_without_tool_menu_or_with_case_ids_is_refused(tmp_path):
    base = load_variants(["v0_baseline"])[0]
    failures = analyse(run_all_variants(names=["v0_baseline"])[0].runs)
    with pytest.raises(ValueError):
        suggest_variant(ReplyLLM("I forgot the menu"), base, failures, folder=tmp_path)
    with pytest.raises(ValueError, match="case ids"):
        suggest_variant(ReplyLLM(f"<<TOOL_MENU>> handle {failures[0].case_id} like this"), base, failures,
                        folder=tmp_path)
