"""
server.py: a TEST stand-in for the OpenTelemetry Collector (standard library only).

It accepts OTLP/HTTP exports (protobuf) on :4318 and keeps them in memory, so a test can
fetch them and decode them with opentelemetry-proto:

    POST /v1/traces, /v1/metrics   store the body, answer 200 with an empty protobuf message
    GET  /dump                     [{"path": "/v1/traces", "body": "<base64>"}, ...]
    GET  /                         200 (healthcheck)
"""
import base64
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RECEIVED: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):                                   # noqa: N802
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        RECEIVED.append({"path": self.path, "body": base64.b64encode(body).decode()})
        self.send_response(200)
        self.send_header("Content-Type", "application/x-protobuf")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):                                    # noqa: N802
        data = json.dumps(RECEIVED if self.path == "/dump" else {"status": "ok"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", int(sys.argv[1]) if len(sys.argv) > 1 else 4318), Handler).serve_forever()
