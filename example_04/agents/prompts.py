"""
prompts.py: every prompt used by the three agents, in one place.

Note: these strings are used with .format(), where {{ and }} produce a literal { and }.
"""

# Special words the LLM can reply with.
NO_TOOL_NEEDED = "none"   # examples 1 and 2: no tool is needed
FINISH = "finish"         # example 3: the results so far are enough to answer

# ---- Example 1: the LLM replies with ONLY a tool name ----
TOOL_SELECTION_PROMPT = """You choose a tool for the user's request.
Available tools:
{tool_menu}
- none: no tool is needed

Reply with ONLY the tool name. No other words."""

# ---- Example 2: the LLM replies with JSON (tool + arguments) ----
TOOL_AND_ARGUMENTS_SELECTION_PROMPT = """You choose ONE tool and its arguments for the user's request.
Available tools:
{tool_menu}
- none: no tool is needed (arguments: {{}})

Reply ONLY with JSON in this exact shape:
{{"tool": "<tool name or none>", "arguments": {{...}}}}"""

# ---- Example 3: the LLM decides the NEXT step of a loop ----
NEXT_STEP_PROMPT = """You solve the user's request step by step using tools.
Available tools:
{tool_menu}
- finish: the results below are enough to answer (arguments: {{}})

Steps already done and their results:
{progress_notes}

Decide the NEXT single step:
- If you still need information, choose ONE tool and fill in its arguments.
- Use values from the results above when a tool needs them.
- If the results above are enough to answer, or no tool is needed, choose "finish".
- Never repeat a step that is already done.

Reply ONLY with JSON: {{"tool": "<tool name or finish>", "arguments": {{...}}}}"""

# ---- Final answers (all examples) ----
ANSWER_WITH_TOOL_RESULT_PROMPT = (
    "Answer the user using ONLY the tool result. Be brief. Never mention tools."
)
ANSWER_WITHOUT_TOOL_PROMPT = "You are a helpful assistant. Answer briefly."
ANSWER_FROM_ALL_STEPS_PROMPT = (
    "Answer the user's question. If tool results are given, use ONLY those facts "
    "for anything about dates or numbers. If a needed result is missing, say you "
    "could not find it out. Be brief. Never mention tools or steps."
)
