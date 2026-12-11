"""
app.py: the analytics service: example 24's data agent behind HTTP, for STAFF questions.

    POST /v1/ask        {"question": "..."} -> {"status", "answer", "code", "result", "trail"}
    GET  /health/live   the process answers
    GET  /health/ready  the model server answers and the sandbox level works here

No authentication of its own, ON PURPOSE: the service is on an internal network that only
agent-api shares (compose.yaml), and agent-api checks the STAFF key and writes the audit line.
A token here would be one more secret inside the box that runs model-written code.
"""
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx2
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from agent.data_agent import DataAgent
from agent.result_checks import ResultChecks
from agent.runner import SandboxRunner, unavailable_reason
from agent.schema_card import load, schema_card
from llm import LLMClient

from .logs import REQUEST_ID, request_id_from
from .settings import Settings

log = logging.getLogger("analytics_api")
DATA = Path(__file__).resolve().parent.parent / "dataset" / "orders.csv"


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def create_app(settings: Settings, model=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        llm = model or LLMClient(base_url=settings.model_base_url, api_key="ollama", model_name=settings.model_name,
                                 timeout_seconds=settings.model_timeout_seconds)
        runner = SandboxRunner(DATA, settings.sandbox, settings.code_timeout_seconds)    # fails if unavailable
        app.state.agent = DataAgent(llm, runner, schema_card(DATA), checks=ResultChecks(load(DATA)))
        app.state.http = httpx2.AsyncClient(timeout=3.0)
        log.info("analytics ready", extra={"sandbox": settings.sandbox})
        yield
        await app.state.http.aclose()

    app = FastAPI(title="ShopEasy analytics", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        token = REQUEST_ID.set(request_id_from(request.headers.get("x-request-id"), uuid.uuid4().hex[:16]))
        start = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = REQUEST_ID.get()
            return response
        finally:
            log.log(logging.DEBUG if request.url.path.startswith("/health") else logging.INFO, "request",
                    extra={"path": request.url.path, "duration_ms": round((time.perf_counter() - start) * 1000, 1)})
            REQUEST_ID.reset(token)

    @app.get("/health/live")
    async def live():
        return {"status": "ok", "service": "analytics"}

    @app.get("/health/ready")
    async def ready(request: Request):
        checks = {"sandbox": "ok" if unavailable_reason(settings.sandbox) is None else "unavailable", "model": "down"}
        try:
            response = await request.app.state.http.get(f"{settings.model_base_url}/models")
            checks["model"] = "ok" if response.status_code == 200 else "down"
        except httpx2.HTTPError:
            pass
        ok = all(v == "ok" for v in checks.values())
        return JSONResponse({"status": "ok" if ok else "not_ready", **checks}, status_code=200 if ok else 503)

    @app.post("/v1/ask")
    async def ask(body: Question, request: Request):
        answer = await run_in_threadpool(request.app.state.agent.ask, body.question)
        log.info("answered", extra={"status": answer.status, "attempts": answer.attempts})
        return {"status": answer.status, "answer": answer.answer, "code": answer.code, "result": answer.result,
                "trail": answer.trail, "sandbox": settings.sandbox}

    return app
