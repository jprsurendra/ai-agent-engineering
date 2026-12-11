"""
Tests for example 19, part 2: structured outputs. No Ollama: tests/fake_openai.py over real HTTP.

The fake decides what the "model" replies, so these tests prove the PLUMBING (what is sent,
what is refused, what is counted), not which approach a real model does better. That number
comes from `python3 main.py --triage` on your model.
"""
import json

from llm import LLMClient
from tests.fake_openai import FakeOpenAI, script
from triage import JsonPromptTriage, StructuredTriage, strict_json_schema
from triage.measure import compare, format_comparison, load_messages

GOOD = {"category": "refund", "priority": "normal", "order_id": "ORD-100002", "summary": "Wants to return a bedsheet."}


def client(fake):
    return LLMClient(base_url=fake.url, api_key="test", model_name="qwen2.5:3b")


def test_strict_schema_lists_every_field_and_allows_nothing_else():
    schema = strict_json_schema()
    assert schema["required"] == ["category", "priority", "order_id", "summary"]      # order_id too: nullable
    assert schema["additionalProperties"] is False
    assert schema["properties"]["order_id"]["anyOf"][1] == {"type": "null"}
    assert schema["properties"]["priority"]["enum"] == ["low", "normal", "high", "urgent"]
    assert "title" not in json.dumps(schema) and "default" not in json.dumps(schema)


def test_what_each_extractor_sends():
    with FakeOpenAI(script(json.dumps(GOOD))) as fake:
        StructuredTriage(client(fake)).triage("return ORD-100002")
        JsonPromptTriage(client(fake)).triage("return ORD-100002")
        structured, prompted = fake.requests
    assert structured["response_format"]["type"] == "json_schema"
    assert structured["response_format"]["json_schema"]["name"] == "ticket_triage"
    assert structured["response_format"]["json_schema"]["schema"] == strict_json_schema()
    assert "response_format" not in prompted and "Reply with ONE JSON object" in prompted["messages"][0]["content"]


def test_json_prompting_finds_the_json_inside_prose():
    with FakeOpenAI(script("Sure! Here is the triage:\n" + json.dumps(GOOD) + "\nHope this helps.")) as fake:
        result = JsonPromptTriage(client(fake)).triage("return ORD-100002")
    assert result.outcome == "valid" and result.triage.order_id == "ORD-100002"


def test_a_refused_reply_is_repaired_once_with_the_field_errors():
    first = json.dumps({**GOOD, "category": "Refund"})
    with FakeOpenAI(script(first, json.dumps(GOOD))) as fake:
        result = JsonPromptTriage(client(fake)).triage("return ORD-100002")
        repair = fake.requests[1]["messages"][-1]["content"]
    assert result.outcome == "repaired" and result.attempts == 2
    assert result.errors == ["category: Input should be 'order_status', 'refund', 'damaged_item', 'payment', "
                             "'account' or 'other'"]
    assert repair.startswith("That reply was refused: category:") and repair.endswith("Send the corrected JSON object only.")


def test_structured_replies_are_still_validated():
    cases = {
        json.dumps({**GOOD, "order_id": "100002"}): "order_id: String should match pattern",
        json.dumps({**GOOD, "confidence": 0.9}): "confidence: Extra inputs are not permitted",
        '{"category": "refund", "prio': "the JSON object was cut off",
        '{"category": "refund", "priority": }': "the reply was not valid JSON",
        json.dumps({**GOOD, "summary": "x" * 200}): "summary: String should have at most 120 characters",
    }
    for reply, error in cases.items():
        with FakeOpenAI(script(reply)) as fake:
            result = StructuredTriage(client(fake)).triage("return ORD-100002")
        assert result.outcome == "failed" and result.attempts == 2, reply
        assert result.errors[0].startswith(error), result.errors
        assert "xxxxxxxx" not in result.errors[0]                         # the reply's text is never echoed


def test_compare_counts_outcomes_fields_calls_and_tokens():
    labels = {m["message"]: m["expected"] for m in load_messages()}
    seen = {}

    def reply(body):
        message = body["messages"][1]["content"]
        expected = labels[message]
        answer = json.dumps({**expected, "summary": "A customer message."})
        if "response_format" in body:
            return answer                                                  # this fake obeys the schema
        seen[message] = seen.get(message, 0) + 1
        if message.startswith("Money was taken"):                         # never valid
            return "I am sorry to hear that!"
        if message.startswith(("The office chair", "mera order")) and seen[message] == 1:
            return answer.replace('"category": "', '"category": "X')       # wrong once, fine on repair
        return "Here you go: " + answer

    with FakeOpenAI(reply) as fake:
        json_prompt, structured = compare(client(fake))
    assert (json_prompt.count("valid"), json_prompt.count("repaired"), json_prompt.count("failed")) == (11, 2, 1)
    assert (structured.count("valid"), structured.count("repaired"), structured.count("failed")) == (14, 0, 0)
    assert json_prompt.calls == 17 and structured.calls == 14                 # 11 + 2x2 + 1x2
    assert round(json_prompt.accuracy("priority"), 3) == round(13 / 14, 3) and structured.accuracy("order_id") == 1.0
    table = format_comparison([json_prompt, structured])
    assert table.splitlines()[1].startswith("json_prompt     11        2      1")
    assert "json_prompt  T04 failed   wrong: category, priority, order_id  refused: the reply contained no JSON" in table


def test_main_triage_prints_the_table():
    import os
    import subprocess
    import sys
    from pathlib import Path
    labels = {m["message"]: m["expected"] for m in load_messages()}

    def reply(body):
        return json.dumps({**labels[body["messages"][1]["content"]], "summary": "A customer message."})
    with FakeOpenAI(reply) as fake:
        env = {**os.environ, "BASE_URL": fake.url, "API_KEY": "test", "MODEL": "qwen2.5:3b"}
        out = subprocess.run([sys.executable, "main.py", "--triage"], cwd=Path(__file__).resolve().parent.parent,
                             env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines()[0].split() == ["extractor", "valid", "repaired", "failed", "category", "priority",
                                                  "order_id", "calls", "tokens"]
    assert "structured      14        0      0     100%     100%     100%    14" in out.stdout
