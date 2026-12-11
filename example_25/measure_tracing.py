"""
measure_tracing.py: what does tracing cost per request? Same requests, tracing off vs on.

    python3 measure_tracing.py --requests 300

Each mode runs in its OWN process (OpenTelemetry's providers are global, set once):
    off      no provider: the API is a no-op
    on       SDK + BatchSpanProcessor + OTLP/HTTP exporter to a local sink (a real export)
    sampled  the same, keeping 10% of traces (parentbased_traceidratio 0.1); metrics are not sampled

Everything runs on this machine: the fake model, the real mcp-server (a thread) and agent-api
(TestClient). So the numbers are the overhead of OUR stack, without any model time; with a
real model one call takes 0.5-10 s.
"""
import argparse
import hashlib
import json
import os
import secrets
import statistics
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_mode(mode: str, count: int) -> dict:
    for folder in ("services/mcp_server", "services/agent_api", "testing/fake_llm", "."):
        sys.path.insert(0, str(ROOT / folder))
    from tests.conftest import ThreadServer, free_port

    exported = {"requests": 0}
    if mode in ("on", "sampled"):
        if mode == "sampled":                                     # keep 10% of traces
            os.environ.update({"OTEL_TRACES_SAMPLER": "parentbased_traceidratio", "OTEL_TRACES_SAMPLER_ARG": "0.1"})

        class Sink(BaseHTTPRequestHandler):
            def do_POST(self):                                    # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                exported["requests"] += 1
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass
        sink_port = free_port()
        threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", sink_port), Sink).serve_forever, daemon=True).start()
        os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = f"http://127.0.0.1:{sink_port}"
        from agent_api.telemetry import setup_telemetry, shutdown_telemetry
        setup_telemetry("agent-api")

    import server as fake
    llm_port = free_port()
    httpd = fake.serve(llm_port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    token, key = secrets.token_hex(32), "measure-" + secrets.token_hex(8)
    mcp_port = free_port()
    os.environ.update({"MCP_TOKEN": token, "MCP_ALLOWED_HOSTS": f"127.0.0.1:{mcp_port}",
                       "AGENT_MODEL_BASE_URL": f"http://127.0.0.1:{llm_port}/v1",
                       "AGENT_MCP_URL": f"http://127.0.0.1:{mcp_port}/mcp", "AGENT_MCP_TOKEN": token,
                       "AGENT_API_KEY_SHA256": hashlib.sha256(key.encode()).hexdigest()})
    from fastapi.testclient import TestClient

    from agent_api.app import create_app as create_agent
    from agent_api.settings import Settings as AgentSettings
    from mcp_server.app import create_app as create_mcp
    from mcp_server.settings import Settings as McpSettings
    mcp = ThreadServer(create_mcp(McpSettings()), mcp_port).start()
    times = []
    with TestClient(create_agent(AgentSettings())) as client:
        for i in range(count + 20):
            start = time.perf_counter()
            response = client.post("/v1/ask", json={"message": "Where is ORD-100003?"}, headers={"X-API-Key": key})
            assert response.status_code == 200
            if i >= 20:                                            # the first 20 warm up
                times.append((time.perf_counter() - start) * 1000)
    mcp.stop()
    if mode in ("on", "sampled"):
        shutdown_telemetry()
    times.sort()
    return {"mode": mode, "median_ms": round(statistics.median(times), 2),
            "p95_ms": round(times[int(len(times) * 0.95) - 1], 2), "exports": exported["requests"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--mode", choices=["off", "on", "sampled"])
    options = parser.parse_args()
    if options.mode:
        print(json.dumps(run_mode(options.mode, options.requests)))
        return
    results = []
    for mode in ("off", "on", "sampled", "off", "on", "sampled"):  # twice each, alternating
        done = subprocess.run([sys.executable, __file__, "--mode", mode, "--requests", str(options.requests)],
                              capture_output=True, text=True, cwd=ROOT)
        results.append(json.loads(done.stdout.strip().splitlines()[-1]))
    print(f"{options.requests} requests per run (fake model, real mcp-server, in-process agent-api)\n")
    print(f"{'tracing':<9} {'median ms':>10} {'p95 ms':>8} {'OTLP exports':>13}")
    for r in results:
        print(f"{r['mode']:<9} {r['median_ms']:>10} {r['p95_ms']:>8} {r['exports']:>13}")


if __name__ == "__main__":
    main()
