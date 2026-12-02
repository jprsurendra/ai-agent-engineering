"""
variant.py: one EXPERIMENT VARIANT = one version of the things we can tune without code.

    experiments/variants/v1_answer_rules/
        prompt.txt      the agent's system prompt
        variant.json    {"description": "...", "tool_descriptions": {"tool_name": "better description"}}

prompt.txt is plain text. Write JSON braces normally; mark the two places that
are filled in at run time:
    <<SERVER_NAME>>   the MCP server's name
    <<TOOL_MENU>>     the tool list (with this variant's descriptions)

tool_descriptions REPLACE the server's descriptions in the menu the LLM sees,
so you can test a new description BEFORE changing the server. When a variant
wins, copy its descriptions into the server's docstrings (shop_server/server.py).
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

VARIANTS_FOLDER = Path(__file__).resolve().parent / "variants"
REQUIRED_MARKERS = ("<<TOOL_MENU>>",)


@dataclass
class Variant:
    name: str
    description: str
    prompt_text: str                                    # with <<MARKERS>>, as written in prompt.txt
    tool_descriptions: dict[str, str] = field(default_factory=dict)

    def prompt_template(self) -> str:
        """prompt.txt -> a str.format template for McpToolAgent: braces escaped, markers -> {fields}."""
        escaped = self.prompt_text.replace("{", "{{").replace("}", "}}")
        return escaped.replace("<<TOOL_MENU>>", "{tool_menu}").replace("<<SERVER_NAME>>", "{server_name}")


def validate_prompt(prompt_text: str) -> None:
    missing = [marker for marker in REQUIRED_MARKERS if marker not in prompt_text]
    if missing:
        raise ValueError(f"prompt is missing {missing}")
    if len(prompt_text) > 6000:
        raise ValueError("prompt is longer than 6000 characters")


def load_variant(folder: Path) -> Variant:
    folder = Path(folder)
    prompt_text = (folder / "prompt.txt").read_text(encoding="utf-8").strip()
    validate_prompt(prompt_text)
    settings = json.loads((folder / "variant.json").read_text(encoding="utf-8")) \
        if (folder / "variant.json").exists() else {}
    descriptions = settings.get("tool_descriptions", {})
    if not isinstance(descriptions, dict) or not all(isinstance(text, str) and text.strip()
                                                     for text in descriptions.values()):
        raise ValueError(f"{folder.name}: tool_descriptions must map tool names to non-empty text")
    return Variant(folder.name, settings.get("description", ""), prompt_text, descriptions)


def load_variants(names: list[str] | None = None, folder: Path = VARIANTS_FOLDER) -> list[Variant]:
    """All variants (sorted by folder name), or only the given names."""
    available = {path.name: path for path in sorted(folder.iterdir()) if (path / "prompt.txt").exists()}
    if names:
        unknown = [name for name in names if name not in available]
        if unknown:
            raise ValueError(f"unknown variant(s) {unknown}. Available: {', '.join(available)}")
        return [load_variant(available[name]) for name in names]
    return [load_variant(path) for path in available.values()]
