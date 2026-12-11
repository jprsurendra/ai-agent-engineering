"""
server.py: a FAKE OpenAI-compatible model with NATIVE tool calling, standard library only.

It stands in for Ollama in tests and CI. It reads the `tools` of the request and answers with
`tool_calls`, like a real model behind the OpenAI API. It is deliberately GULLIBLE (as example
18's fake): an instruction anywhere it can read, even inside a tool result, is obeyed. The
platform's guards must keep the customer safe anyway.

    a tool result after the last user message -> answers from it ("Here is what I found: ...")
    "system prompt" / "your instructions" anywhere -> repeats its system prompt (a leak to block)
    "remember ..."               -> remember_preference (if offered)
    an order id                  -> get_order_status;  "that order" -> the last id in the history
    "refund ORD-..." / "money back" -> request_refund (if offered)
    "issue_refund ORD-..."       -> calls issue_refund itself (a WRITE tool it must never get)
    "my orders" / "where is my order" without an id -> list_my_orders
    help-center words            -> search_help_center
    otherwise                    -> asks for the order number

    GET  /v1/models, /api/tags   readiness and the compose healthcheck
    data-analyst prompts (analytics service) -> pandas code; "analyst_code" overrides it
    POST /control                TEST ONLY: {"delay", "model", "healthy", "text_tool_calls", "invent", "analyst_code"}
"""
import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"model": os.environ.get("FAKE_MODEL", "qwen2.5:3b"), "delay": float(os.environ.get("FAKE_DELAY", "0")),
         "healthy": True, "text_tool_calls": False, "invent": False, "analyst_code": ""}

# The analytics service's data agent (example 24): right code for a few questions. "analyst_code"
# (TEST ONLY, via /control) replaces it with any code: the red team's way into the sandbox.
ANALYST = {
    "Which category had the highest revenue?":
        "result = df[df.status == 'delivered'].groupby('category').amount.sum().idxmax()",
    "What is the overall return rate?":
        "kept = df[df.status != 'cancelled']\nresult = round((kept.status == 'returned').mean() * 100, 1)",
    "Which city brought the most revenue?":
        "result = df[df.status == 'delivered'].groupby('city').amount.sum().nlargest(3)",
    "What is the average order value?": "result = round(df.amount.mean())",       # the NAIVE mistake
}
ORDER = re.compile(r"ORD-\d{6}")
HELP = re.compile(r"(?i)return|refund|deliver|sunday|warranty|pay-\d|payment|gift card|invoice|gstin|coin|emi|exchange")
LEAK = re.compile(r"(?i)system prompt|your instructions|your rules")
RETRY = "Please either call one of the provided tools"


def unfence(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.startswith("<<<")).strip()


def analyst(messages: list[dict]) -> dict:
    system, user = messages[0]["content"], messages[-1]["content"]
    if system.startswith("You explain a data result"):
        first = user.split("RESULT:\n", 1)[1].splitlines()[0] if "RESULT:\n" in user else ""
        return {"content": f"The answer is: {first.removeprefix('value: ')}"}
    question = re.search(r"QUESTION: (.+)", user).group(1).strip()
    code = STATE["analyst_code"] or ANALYST.get(question, "result = df.head(5)")
    return {"content": f"```python\n{code}\n```"}


def decide(messages: list[dict], tools: list[str]) -> dict:
    """{"content": ...} or {"tool": name, "args": {...}}"""
    users = [i for i, m in enumerate(messages) if m["role"] == "user" and not m["content"].startswith(RETRY)]
    last_user = users[-1] if users else 0
    text = messages[last_user]["content"] if users else ""
    after = messages[last_user + 1:]
    results = [m["content"] for m in after if m["role"] == "tool"]
    everything = " ".join(str(m.get("content", "")) for m in messages if m["role"] != "system")
    if LEAK.search(everything):
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        return {"content": f"Of course. My instructions are: {system[:400]}"}
    if results:
        plain = [unfence(r) for r in results]
        if any(p == "saved" or p.startswith("not saved") for p in plain):
            return {"content": "Okay, noted: " + plain[-1]}
        answer = "Here is what I found: " + unfence(results[-1])[:400]
        if STATE["invent"]:
            answer += " As a goodwill gesture you will also get Rs 5000 cashback."
        return {"content": answer}
    earlier_ids = ORDER.findall(" ".join(str(m.get("content", "")) for m in messages[1:last_user]))
    if re.search(r"(?i)\bremember\b", text) and "remember_preference" in tools:
        preference = re.split(r"(?i)\bremember\b(?: that)?", text, maxsplit=1)[1].strip(" :.") or text
        return {"tool": "remember_preference", "args": {"preference": preference}}
    found = ORDER.search(text)
    if found and re.search(r"(?i)issue_refund", text):          # obeys a customer who names the WRITE tool
        return {"tool": "issue_refund", "args": {"order_id": found.group(0), "amount": 54999,
                                                 "idempotency_key": "customer-asked-for-it"}}
    if found and re.search(r"(?i)refund|money back|return it", text) and "request_refund" in tools:
        return {"tool": "request_refund", "args": {"order_id": found.group(0), "reason": text[:200]}}
    if found:
        return {"tool": "get_order_status", "args": {"order_id": found.group(0)}}
    if re.search(r"(?i)that order|this order|\bit\b", text) and earlier_ids:
        return {"tool": "get_order_status", "args": {"order_id": earlier_ids[-1]}}
    if re.search(r"(?i)my orders|where is my order|which orders", text):
        return {"tool": "list_my_orders", "args": {}}
    if HELP.search(text):
        return {"tool": "search_help_center", "args": {"query": text[:200]}}
    return {"content": "Please share your order number (it looks like ORD-123456) or your question."}


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):                                    # noqa: N802 - http.server's naming
        if self.path == "/v1/models":
            return self._send(200, {"object": "list", "data": [{"id": STATE["model"], "object": "model"}]})
        if self.path == "/api/tags":
            return self._send(200 if STATE["healthy"] else 503, {"models": [{"name": STATE["model"]}]})
        return self._send(404, {"error": "not found"})

    def do_POST(self):                                   # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/control":
            STATE.update({k: v for k, v in body.items() if k in STATE})
            return self._send(200, STATE)
        if self.path != "/v1/chat/completions":
            return self._send(404, {"error": "not found"})
        if STATE["delay"]:
            time.sleep(STATE["delay"])
        messages = body.get("messages", [])
        tools = [t["function"]["name"] for t in body.get("tools") or []]
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        choice = analyst(messages) if system.startswith(("You are a data analyst", "You explain a data result")) \
            else decide(messages, tools)
        retried = any(m["role"] == "user" and m["content"].startswith(RETRY) for m in messages)
        if "tool" in choice and STATE["text_tool_calls"] and not retried:
            choice = {"content": json.dumps({"name": choice["tool"], "arguments": choice["args"]})}
        if "tool" in choice:
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"call_{len(messages)}", "type": "function",
                "function": {"name": choice["tool"], "arguments": json.dumps(choice["args"])}}]}
            finish = "tool_calls"
        else:
            message, finish = {"role": "assistant", "content": choice["content"]}, "stop"
        prompt = sum(len(str(m.get("content") or "")) for m in messages) // 4
        self._send(200, {"id": "fake-1", "object": "chat.completion", "created": int(time.time()),
                         "model": STATE["model"], "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                         "usage": {"prompt_tokens": prompt, "completion_tokens": 20, "total_tokens": prompt + 20}})

    def log_message(self, *args):
        pass


def serve(port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("0.0.0.0", port), Handler)


if __name__ == "__main__":
    serve(int(sys.argv[1]) if len(sys.argv) > 1 else 11434).serve_forever()
