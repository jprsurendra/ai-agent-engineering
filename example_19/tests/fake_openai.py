"""
fake_openai.py: a tiny OpenAI-compatible server (POST /v1/chat/completions) for tests.

The real openai library talks to it over real HTTP, so the request we SEND (tools, messages,
tool_call_id) and the reply we PARSE (tool_calls with raw argument strings) are both tested.
It is not a model: `reply(body)` is a script that returns one of

    "some text"                                   a normal answer
    {"calls": [("get_order_status", '{"order_id": "ORD-100001"}'), ...]}
                                                  tool calls; the arguments are the RAW string, so a
                                                  test can send broken JSON like a small model might
`requests` keeps every request body.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeOpenAI:
    def __init__(self, reply):
        self.reply, self.requests = reply, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                outer.requests.append(body)
                answer = outer.reply(body)
                calls = answer.get("calls", []) if isinstance(answer, dict) else []
                message = {"role": "assistant", "content": None if calls else answer}
                if calls:
                    message["tool_calls"] = [{"id": f"call_{len(outer.requests)}_{i}", "type": "function",
                                              "function": {"name": name, "arguments": raw}}
                                             for i, (name, raw) in enumerate(calls)]
                data = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                                   "choices": [{"index": 0, "message": message,
                                                "finish_reason": "tool_calls" if calls else "stop"}],
                                   "usage": {"prompt_tokens": 100 + len(json.dumps(body)) // 4,
                                             "completion_tokens": 20, "total_tokens": 0}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def script(*steps):
    """Reply with the steps in order (the last one repeats)."""
    state = {"i": 0}

    def reply(body):
        step = steps[min(state["i"], len(steps) - 1)]
        state["i"] += 1
        return step(body) if callable(step) else step
    return reply


def last_tool_result(body):
    """The content of the newest tool message: lets a scripted answer quote a real tool result."""
    return next(m["content"] for m in reversed(body["messages"]) if m["role"] == "tool")
