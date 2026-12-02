"""
leaderboard.py: compare variants side by side, pick a winner, and check it on held-out cases.

How the winner is picked (on the DEV split):
    1. highest pass rate
    2. if equal: fewer flaky cases
    3. if equal: fewer tokens per run (cheaper and usually faster)

Then the winner and the baseline both run on the TEST split. If the winner is
not better there too, the "improvement" only fitted the dev questions.
"""
from .experiment_runner import VariantResult


def flaky_count(summary: dict) -> int:
    return sum(1 for entry in summary["cases"].values() if entry["status"] == "flaky")


def tokens_per_run(summary: dict) -> int:
    average = summary["average_per_run"]
    return average["prompt_tokens"] + average["completion_tokens"]


def pick_winner(results: list[VariantResult]) -> VariantResult:
    return max(results, key=lambda result: (result.summary["pass_rate"], -flaky_count(result.summary),
                                            -tokens_per_run(result.summary)))


def format_leaderboard(results: list[VariantResult], baseline_name: str) -> str:
    baseline = next((result for result in results if result.variant.name == baseline_name), results[0])
    header = f"{'variant':<24}{'pass':>8}{'flaky':>7}{'LLM calls':>11}{'tokens':>9}{'p50':>8}   vs {baseline.variant.name}"
    lines = [header, "-" * len(header)]
    for result in sorted(results, key=lambda item: -item.summary["pass_rate"]):
        summary = result.summary
        delta = round(summary["pass_rate"] - baseline.summary["pass_rate"], 1)
        lines.append(f"{result.variant.name:<24}{summary['pass_rate']:>7}%{flaky_count(summary):>7}"
                     f"{summary['average_per_run']['llm_calls']:>11}{tokens_per_run(summary):>9}"
                     f"{summary['latency_ms']['p50'] / 1000:>7.2f}s   "
                     f"{'-' if result is baseline else f'{delta:+}%'}")
    return "\n".join(lines)


def format_confirmation(baseline: VariantResult, winner: VariantResult) -> tuple[str, bool]:
    """Text for the held-out check, and True if the winner is really better there."""
    before, after = baseline.summary["pass_rate"], winner.summary["pass_rate"]
    holds = after > before
    verdict = ("the improvement HOLDS on held-out cases" if holds else
               "NOT better on held-out cases: the change probably only fits the dev questions")
    return f"TEST split: {baseline.variant.name} {before}% -> {winner.variant.name} {after}%  => {verdict}", holds
