"""
app.py: the ShopEasy agent as a web API (FastAPI).

    GET    /                    a small chat page (static/index.html)
    POST   /sessions            start a conversation -> {"session_id": ...}
    GET    /sessions/{id}       the turns kept for that conversation
    DELETE /sessions/{id}       forget it
    POST   /chat                ask, wait, get the whole answer as JSON
    POST   /chat/stream         ask, and receive live progress as Server-Sent Events
    GET    /health              is the service able to answer? (for load balancers / monitoring)
    GET    /metrics             counters and latencies (for dashboards)
    GET    /docs                interactive API documentation (made by FastAPI)

One request to /chat goes through these layers, each with one job:

    auth (optional bearer token) -> rate limit per client (429) -> session (404 if unknown)
      -> session lock (one message at a time per session)
      -> concurrency slot (at most N agent runs; wait, or 503)
      -> SupportService.answer()   (example 15: budget, deadline, retries, fallback, friendly errors)
      -> save the turn, record metrics, reply

Long-lived things (the MCP connection, the LLM client, the session store) are
created ONCE in `lifespan` when the server starts, and shared by all requests.
"""
import asyncio
import hmac
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from mcp_client import McpToolbox
from resilience import OPEN
from service import RequestLimits, ServiceReply, SupportService
from shop_server import server as shop_mcp_server
from .limits import ConcurrencyLimiter, RateLimiter, ServerBusy, TooManyRequests
from .metrics import Metrics
from .schemas import ChatRequest, ChatResponse, SessionCreated, SessionView
from .sessions import Session, SessionStore
from .settings import Settings

log = logging.getLogger("shopeasy.api")
STATIC_FOLDER = Path(__file__).resolve().parent.parent / "static"


def create_app(settings: Settings | None = None, llm_client=None, mcp_target: Any = shop_mcp_server) -> FastAPI:
    """
    A factory instead of a global `app`: tests build an app with a fake LLM and small
    limits; run_api.py builds the real one. Nothing is shared between them.
    """
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        llm = llm_client
        if llm is None:
            from .llm_factory import build_llm_from_env      # needs .env only for the real server
            llm = build_llm_from_env()
        async with McpToolbox(mcp_target) as toolbox:          # one MCP connection for all requests
            app.state.llm = llm
            app.state.toolbox = toolbox
            app.state.service = SupportService(llm, toolbox, limits=RequestLimits())
            log.info("ready: %d tools", len(toolbox.tool_names))
            yield                                              # the server runs here

    app = FastAPI(title="ShopEasy Agent API", version="1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.sessions = SessionStore(settings.max_sessions, settings.session_ttl_seconds, settings.max_turns_kept)
    app.state.rate_limiter = RateLimiter(settings.requests_per_minute)
    app.state.concurrency = ConcurrencyLimiter(settings.max_concurrent_runs, settings.queue_timeout_seconds)
    app.state.metrics = Metrics()

    # ------------------------------------------------ cross-cutting: errors, metrics, auth
    def error(status: int, code: str, message: str, retry_after: int | None = None) -> JSONResponse:
        headers = {"Retry-After": str(retry_after)} if retry_after else None
        return JSONResponse({"error": {"code": code, "message": message}}, status_code=status, headers=headers)

    @app.exception_handler(TooManyRequests)
    async def too_many(request: Request, exc: TooManyRequests):
        return error(429, "rate_limited", str(exc), exc.retry_after_seconds)

    @app.exception_handler(ServerBusy)
    async def busy(request: Request, exc: ServerBusy):
        return error(503, "busy", "The assistant is busy. Please try again shortly.", exc.retry_after_seconds)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return error(exc.status_code, str(exc.detail).split(":")[0].replace(" ", "_").lower(), str(exc.detail))

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        response = await call_next(request)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")        # "/sessions/{session_id}", not every real id
        app.state.metrics.record_request(request.method, path, response.status_code)
        return response

    def require_token(request: Request) -> None:
        expected = settings.api_token
        if not expected:
            return
        presented = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(presented.encode(), expected.encode()):
            raise HTTPException(401, "unauthorized: missing or wrong API token")

    protected = [Depends(require_token)]

    # ------------------------------------------------ shared steps of /chat and /chat/stream
    def open_session(request: Request, body: ChatRequest) -> Session:
        client = request.client.host if request.client else "unknown"
        app.state.rate_limiter.check(client)              # behind a proxy: use X-Forwarded-For, set by YOUR proxy
        if body.session_id is None:
            return app.state.sessions.create()
        session = app.state.sessions.get(body.session_id)
        if session is None:
            raise HTTPException(404, "session_not_found: unknown or expired session; create a new one")
        return session

    async def run_agent(session: Session, message: str, on_event=None) -> ServiceReply:
        async with session.lock:                          # one message at a time per session
            async with app.state.concurrency.slot():      # at most N runs in the whole service
                reply = await app.state.service.answer(message, conversation=list(session.turns),
                                                       on_event=on_event)
            if reply.ok:                                  # failed turns would only confuse later answers
                app.state.sessions.add_turn(session, message, reply.text)
        app.state.metrics.record_answer(reply.seconds, reply.problem)
        return reply

    def to_response(session: Session, reply: ServiceReply) -> ChatResponse:
        return ChatResponse(session_id=session.session_id, reply=reply.text, ok=reply.ok, problem=reply.problem,
                            llm_calls=reply.llm_calls, cache_hits=reply.cache_hits, tokens=reply.tokens,
                            seconds=reply.seconds)

    # ------------------------------------------------ routes
    @app.get("/", include_in_schema=False)
    async def chat_page():
        return FileResponse(STATIC_FOLDER / "index.html")

    @app.post("/sessions", response_model=SessionCreated, status_code=201, dependencies=protected)
    async def create_session(request: Request):
        app.state.rate_limiter.check(request.client.host if request.client else "unknown")
        return SessionCreated(session_id=app.state.sessions.create().session_id)

    @app.get("/sessions/{session_id}", response_model=SessionView, dependencies=protected)
    async def read_session(session_id: str):
        session = app.state.sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "session_not_found: unknown or expired session")
        return SessionView(session_id=session_id, turns=session.turns)

    @app.delete("/sessions/{session_id}", status_code=204, dependencies=protected)
    async def delete_session(session_id: str):
        if not app.state.sessions.delete(session_id):
            raise HTTPException(404, "session_not_found: unknown or expired session")
        return Response(status_code=204)

    @app.post("/chat", response_model=ChatResponse, dependencies=protected)
    async def chat(body: ChatRequest, request: Request):
        session = open_session(request, body)
        return to_response(session, await run_agent(session, body.message))

    @app.post("/chat/stream", dependencies=protected)
    async def chat_stream(body: ChatRequest, request: Request):
        """
        Server-Sent Events. Each event is two lines and a blank line:
            event: tool_call
            data: {"tool": "get_order_status", "arguments": {"order_id": "ORD-100001"}}

        Events: session, thinking, tool_call, tool_result, answer, error, done.
        Problems found BEFORE the stream starts (429, 404, 401) are normal HTTP errors.
        """
        session = open_session(request, body)            # may raise 429 / 404 as a normal response
        queue: asyncio.Queue = asyncio.Queue()

        async def work() -> None:
            try:
                reply = await run_agent(session, body.message, on_event=lambda e: queue.put_nowait(e))
                queue.put_nowait({"type": "answer", **to_response(session, reply).model_dump()})
            except ServerBusy as exc:
                queue.put_nowait({"type": "error", "code": "busy", "retry_after": exc.retry_after_seconds,
                                  "message": "The assistant is busy. Please try again shortly."})
            finally:
                queue.put_nowait(None)                    # end of stream

        async def events():
            app.state.metrics.active_streams += 1
            task = asyncio.create_task(work())
            try:
                yield sse("session", {"session_id": session.session_id})
                while (event := await queue.get()) is not None:
                    yield sse(event.pop("type"), event)
                yield sse("done", {})
            finally:                                      # also runs when the browser disconnects
                app.state.metrics.active_streams -= 1
                if not task.done():
                    task.cancel()                         # stop working for a user who left

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/health")
    async def health():
        """
        ok        everything closed (normal)
        degraded  some model circuits are open, but at least one model can answer
        down      every model circuit is open -> 503, so a load balancer stops sending users here
        """
        llm = getattr(app.state, "llm", None)
        circuits = llm.health() if hasattr(llm, "health") else {}
        open_count = sum(1 for state in circuits.values() if state == OPEN)
        status = "down" if circuits and open_count == len(circuits) else "degraded" if open_count else "ok"
        body = {"status": status, "models": circuits, "tools": len(app.state.toolbox.tool_names),
                "sessions": len(app.state.sessions)}
        return JSONResponse(body, status_code=503 if status == "down" else 200)

    @app.get("/metrics", dependencies=protected)
    async def metrics():
        m: Metrics = app.state.metrics
        llm = app.state.llm
        return {
            "requests": dict(m.requests),
            "chat_latency_seconds": {"p50": m.latency_percentile(50), "p95": m.latency_percentile(95)},
            "degraded_replies": dict(m.degraded),
            "active_streams": m.active_streams,
            "agent_runs": {"running": app.state.concurrency.running, "waiting": app.state.concurrency.waiting},
            "sessions": len(app.state.sessions),
            "llm": dict(llm.stats.counts) if hasattr(llm, "stats") else {},
        }

    return app


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"
