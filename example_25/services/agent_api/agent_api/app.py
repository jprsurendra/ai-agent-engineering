"""
app.py: agent-api, the HTTP front of the support agent.

    POST /v1/ask       {"message": "..."} with header X-API-Key   -> {"request_id", "answer", "steps"}
    GET  /health/live  the process answers                         (no key; for restarts)
    GET  /health/ready the model server has OUR model and the MCP  (no key; for traffic)
                       server is ready, checked now

Errors a caller can act on, never a stack trace:
    401  missing or unknown API key
    422  the body is not {"message": 1-2000 characters}
    503  the model or the MCP server is not available (with which one)
"""
import hashlib
import hmac
import logging
import time
import uuid
from contextlib import asynccontextmanager

import httpx2
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from .agent import ModelUnavailable, SupportAgent
from .logs import REQUEST_ID, request_id_from
from .settings import Settings
from .tools import McpTools, ToolsUnavailable

log = logging.getLogger("agent_api")


class AskRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


def root_errors(error: BaseException) -> list[BaseException]:
    """anyio wraps errors from inside the MCP client in ExceptionGroups: find the real ones."""
    if isinstance(error, BaseExceptionGroup):
        return [leaf for inner in error.exceptions for leaf in root_errors(inner)]
    return [error]


def create_app(settings: Settings) -> FastAPI:
    hashes = settings.key_hashes()
    mcp_health = settings.mcp_url.rsplit("/mcp", 1)[0] + "/health/ready"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        model = AsyncOpenAI(base_url=settings.model_base_url, api_key=settings.model_api_key.get_secret_value(),
                            timeout=settings.model_timeout_seconds, max_retries=0)
        tools = McpTools(settings.mcp_url, settings.mcp_token.get_secret_value(), settings.mcp_timeout_seconds)
        app.state.agent = SupportAgent(model, settings.model_name, tools, settings.max_steps,
                                       settings.model_provider, settings.trace_content)
        app.state.http = httpx2.AsyncClient(timeout=3.0)
        yield
        await app.state.http.aclose()
        await model.close()

    app = FastAPI(title="ShopEasy agent-api", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        """One id per request (the caller's X-Request-ID if it is safe), one access line per request."""
        request_id = request_id_from(request.headers.get("x-request-id"), uuid.uuid4().hex[:16])
        token = REQUEST_ID.set(request_id)
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            level = logging.DEBUG if request.url.path.startswith("/health") else logging.INFO
            log.log(level, "request", extra={"method": request.method, "path": request.url.path, "status": status,
                                             "duration_ms": round((time.perf_counter() - start) * 1000, 1)})
            REQUEST_ID.reset(token)

    @app.get("/health/live")
    async def live():
        return {"status": "ok", "service": "agent-api"}

    @app.get("/health/ready")
    async def ready(request: Request):
        checks = {"model": await model_ready(request.app.state.http, settings), "mcp": "down"}
        try:
            checks["mcp"] = "ok" if (await request.app.state.http.get(mcp_health)).status_code == 200 else "down"
        except httpx2.HTTPError:
            pass
        status = 200 if all(v == "ok" for v in checks.values()) else 503
        return JSONResponse({"status": "ok" if status == 200 else "not_ready", **checks}, status_code=status)

    @app.post("/v1/ask")
    async def ask(body: AskRequest, request: Request, x_api_key: str = Header(default="")):
        given = hashlib.sha256(x_api_key.encode()).hexdigest()
        if not x_api_key or not any(hmac.compare_digest(given, h) for h in hashes):
            raise HTTPException(status_code=401, detail="missing or unknown API key")
        request_id = REQUEST_ID.get()
        try:
            reply = await request.app.state.agent.ask(body.message)
        except BaseException as error:                     # noqa: BLE001 - mapped below, re-raised otherwise
            causes = root_errors(error)
            for cause in causes:
                if isinstance(cause, ModelUnavailable):
                    log.warning("model unavailable: %s", cause)
                    raise HTTPException(503, detail="the model server is not available") from None
                if isinstance(cause, ToolsUnavailable):
                    log.warning("%s", cause)
                    raise HTTPException(503, detail="the order system (MCP server) is not available") from None
            raise
        log.info("answered", extra={"steps": len(reply.steps), "tools": [s["tool"] for s in reply.steps]})
        return {"request_id": request_id, "answer": reply.answer, "steps": reply.steps}

    return app


async def model_ready(http: httpx2.AsyncClient, settings: Settings) -> str:
    """'ok' only if the model server answers AND lists our model (Ollama: pulled)."""
    try:
        response = await http.get(f"{settings.model_base_url}/models",
                                  headers={"Authorization": f"Bearer {settings.model_api_key.get_secret_value()}"})
        names = {model.get("id") for model in response.json().get("data", [])}
    except (httpx2.HTTPError, ValueError, AttributeError):
        return "down"
    return "ok" if settings.model_name in names else "model_missing"
