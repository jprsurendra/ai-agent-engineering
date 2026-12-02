"""
experiment_runner.py: run the SAME eval for several variants, so they can be compared fairly.

Fair comparison means: same cases, same model, same repeat count, same server.
Only the variant (prompt + tool descriptions) changes.
"""
from collections.abc import Callable
from dataclasses import dataclass

from evaluation import CaseRun, EvalCase, EvalRunner, summarize
from observability import Tracer
from .described_toolbox import DescribedToolbox
from .error_analysis import Failure, analyse
from .variant import Variant


@dataclass
class VariantResult:
    variant: Variant
    split: str
    runs: list[CaseRun]
    summary: dict
    failures: list[Failure]


async def run_variant(variant: Variant, cases: list[EvalCase], split: str, llm_client, toolbox, tracer: Tracer,
                      repeat: int = 1, on_result: Callable[[CaseRun], None] | None = None) -> VariantResult:
    runner = EvalRunner(llm_client, DescribedToolbox(toolbox, variant.tool_descriptions), tracer,
                        system_prompt_template=variant.prompt_template())
    runs = await runner.run_all(cases, repeat=repeat, on_result=on_result)
    summary = summarize(runs, getattr(llm_client, "model_name", "unknown"), repeat)
    summary.update(variant=variant.name, split=split)
    return VariantResult(variant, split, runs, summary, analyse(runs))
