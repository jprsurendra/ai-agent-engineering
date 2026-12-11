"""
example_14: Improving the agent with experiments (prompt and tool-description variants).

    experiments/variants/<name>/   prompt.txt + variant.json (tool_descriptions)
    experiments/                   variant loader, DescribedToolbox, error analysis,
                                   experiment runner, leaderboard, prompt suggester
    evaluation/                    example 13's eval, now with a dev / test split
    agent/, mcp_client/, shop_server/, observability/   from examples 11 and 13

How to run (from inside this folder):
    cd example_14
    python3 main.py --list
    python3 main.py --confirm
    python3 -m pytest -q
"""
