"""
server.py: a FAKE OpenAI-compatible model server, standard library only, for tests and CI.

It stands in for Ollama where Ollama cannot run (no model download, no GPU, Docker Hub not
reachable). It speaks the endpoints agent-api uses:

    GET  /v1/models              {"data": [{"id": FAKE_MODEL}]}   (readiness)
    GET  /api/tags               Ollama's own list, for the compose healthcheck
    POST /v1/chat/completions    a scripted support model:
           tool result in the prompt -> answers from it
           an order id               -> {"tool": "get_order_status", ...}
           a policy word             -> {"tool": "search_policies", ...}
           otherwise                 -> asks for the order number

    POST /control                TEST ONLY: {"delay": 5, "model": "other", "healthy": false}
                                 changes the behaviour at run time, for the failure drills

    FAKE_MODEL=qwen2.5:3b FAKE_DELAY=0 python3 server.py 11434
"""
import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = os.environ.get("FAKE_MODEL", "qwen2.5:3b")
DELAY = float(os.environ.get("FAKE_DELAY", "0"))
HEALTHY = True                                           # /api/tags answers 503 when False (container healthcheck)
ORDER = re.compile(r"ORD-\d{6}")
POLICY = re.compile(r"(?i)return|refund|deliver|sunday|shipping|policy")


def decide(prompt: str) -> str:
    message = prompt.split("\n\nSTEPS SO FAR:", 1)[0]
    results = re.findall(r"TOOL \w+ (?:RESULT|FAILED): (.+)", prompt)
    if results:
        return json.dumps({"answer": f"Here is what I found: {results[-1]}"})
    order = ORDER.search(message)
    if order:
        return json.dumps({"tool": "get_order_status", "args": {"order_id": order.group(0)}})
    if POLICY.search(message):
        return json.dumps({"tool": "search_policies", "args": {"query": message[:200]}})
    return json.dumps({"answer": "Please share your order number (it looks like ORD-123456)."})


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
            return self._send(200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]})
        if self.path == "/api/tags":
            return self._send(200 if HEALTHY else 503, {"models": [{"name": MODEL}]})
        return self._send(404, {"error": "not found"})

    def do_POST(self):                                   # noqa: N802
        global DELAY, MODEL, HEALTHY
        if self.path == "/control":
            change = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            DELAY = float(change.get("delay", DELAY))
            MODEL = str(change.get("model", MODEL))
            HEALTHY = bool(change.get("healthy", HEALTHY))
            return self._send(200, {"delay": DELAY, "model": MODEL, "healthy": HEALTHY})
        if self.path != "/v1/chat/completions":
            return self._send(404, {"error": "not found"})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if DELAY:
            time.sleep(DELAY)
        prompt = "\n".join(m.get("content", "") for m in body.get("messages", []) if m.get("role") == "user")
        content = decide(prompt)
        self._send(200, {"id": "fake-1", "object": "chat.completion", "created": int(time.time()), "model": MODEL,
                         "choices": [{"index": 0, "finish_reason": "stop",
                                      "message": {"role": "assistant", "content": content}}],
                         "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(content) // 4,
                                   "total_tokens": (len(prompt) + len(content)) // 4}})

    def log_message(self, *args):                        # quiet
        pass


def serve(port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("0.0.0.0", port), Handler)


if __name__ == "__main__":
    serve(int(sys.argv[1]) if len(sys.argv) > 1 else 11434).serve_forever()
