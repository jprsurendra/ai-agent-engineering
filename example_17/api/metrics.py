"""
metrics.py: numbers that tell you how the service is doing (GET /metrics).

    requests by endpoint and status    is anything failing? (5xx, 429, 503)
    latency p50 / p95 of chat answers  are users waiting too long?
    active streams, running, waiting   is the service overloaded right now?
    degraded replies by problem        are models failing? budgets too small?

Here as JSON. In production you would expose the same numbers in Prometheus
format and draw them in Grafana; the counting is the same.
"""
import threading
from collections import Counter, deque


class Metrics:
    def __init__(self, latency_window: int = 1000):
        self.requests: Counter = Counter()           # "POST /chat 200" -> count
        self.degraded: Counter = Counter()           # "all_models_failed" -> count
        self.chat_latencies: deque[float] = deque(maxlen=latency_window)
        self.active_streams = 0
        self._lock = threading.Lock()

    def record_request(self, method: str, path: str, status: int) -> None:
        with self._lock:
            self.requests[f"{method} {path} {status}"] += 1

    def record_answer(self, seconds: float, problem: str) -> None:
        with self._lock:
            self.chat_latencies.append(seconds)
            if problem:
                self.degraded[problem] += 1

    def latency_percentile(self, percent: float) -> float:
        values = sorted(self.chat_latencies)
        if not values:
            return 0.0
        return round(values[min(len(values) - 1, max(0, int(round(percent / 100 * len(values))) - 1))], 2)
