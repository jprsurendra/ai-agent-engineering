"""llm_json.py: small helpers for LLM replies: drop <think> blocks, find the JSON object. (Copied from example 21.)"""
import json
import re


def strip_think(text: str) -> str:
    """qwen3 and other thinking models write <think>...</think> before the real reply."""
    text = re.sub(r"(?s)<think>.*?</think>", "", text or "")
    return text.split("</think>")[-1].strip()                      # an unclosed block at the start


def json_object(text: str) -> dict | None:
    text = strip_think(text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None
