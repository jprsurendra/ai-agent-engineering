"""trace_viewer.py: print one trace as an indented tree (python3 main.py --show-trace <id>)."""
from .tracer import Span


def format_trace(spans: list[Span]) -> str:
    if not spans:
        return "trace not found"
    children: dict[str | None, list[Span]] = {}
    for span in spans:
        children.setdefault(span.parent_id, []).append(span)
    lines: list[str] = []

    def add(span: Span, depth: int) -> None:
        details = []
        if span.kind == "llm":
            if span.attributes.get("prompt_tokens") is not None:
                details.append(f"tokens in {span.attributes['prompt_tokens']} / out {span.attributes['completion_tokens']}")
            details.append(f"reply: {span.attributes.get('reply', '')[:90]}")
        elif span.kind == "tool":
            details.append(f"args {span.attributes.get('arguments')}")
            details.append(f"-> {span.attributes.get('result', '')[:90]}")
        elif span.kind == "agent":
            details.append(f"answer: {span.attributes.get('answer', '')[:90]}")
        status = "" if span.status == "ok" else f"  ERROR {span.error[:80]}"
        lines.append(f"{'   ' * depth}{span.kind:<5} {span.name:<26} {span.duration_ms / 1000:6.2f}s{status}")
        for detail in details:
            lines.append(f"{'   ' * depth}{'':<5} {detail}")
        for child in children.get(span.span_id, []):
            add(child, depth + 1)

    for root in children.get(None, []):
        lines.insert(0, f"trace {root.trace_id}")
        add(root, 0)
    return "\n".join(lines)
