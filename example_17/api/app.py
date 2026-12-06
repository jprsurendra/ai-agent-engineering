"""
app.py: the ShopEasy agent as a web API (FastAPI).

    GET    /                    a small chat page (static/index.html)
    POST   /sessions            start a conversation -> {"session_id": ...}
    GET    /sessions/{id}       the turns kept for that conversation
    DELETE /sessions/{id}       forget it
    POST   /chat                ask, wait, get the whole answer as JSON
    POST   /chat/stream         ask, and receive live progress as Server-Sent Events
    GET    /me/memories         (example 17) what the assistant remembers about me
    DELETE /me/memories/{id}    (example 17) forget one thing
    DELETE /me                  (example 17) "forget me": all memories and open conversations
    GET    /health              is the service able to answer? (for load balancers / monitoring)
    GET    /metrics             counters and latencies (for dashboards)
    GET    /docs                interactive API documentation (made by FastAPI)

One request to /chat goes through these layers, each with one job:

    auth (optional bearer token) -> rate limit per client (429) -> session (404 if unknown)
      -> session lock (one message at a time per session)
      -> concurrency slot (at most N agent runs; wait, or 503)
      -> SupportService.answer()   (example 15: budget, deadline, retries, fallback, friendly errors)
      -> save the turn, record metrics, reply

Example 17, long-term memory:

    who is asking?   the X-User-Id header (no header = anonymous: the chat works, nothing is remembered)
    before the run:  memory.recall(user, question)   -> facts for the prompt, marked as DATA
    after the reply: memory.remember(user, q, a)     -> runs AFTER the reply was sent (BackgroundTasks /
                     after the "answer" event), so remembering never makes the customer wait
                     old turns that no longer fit the window -> folded into session.summary

    DEMO ONLY: X-User-Id is trusted as sent. In production the user id comes from YOUR login
    (a verified token / session cookie at the gateway), never from a header the browser can set.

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

import anyio
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from mcp_client import McpToolbox
from memory import ConversationSummarizer, LongTermMemory, MemoryExtractor, MemoryStore
from resilience import OPEN
from service import RequestLimits, ServiceReply, SupportService
from shop_server import server as shop_mcp_server
from .limits import ConcurrencyLimiter, RateLimiter, ServerBusy, TooManyRequests
from .metrics import Metrics
from .schemas import (USER_ID_PATTERN, ChatRequest, ChatResponse, ForgetMeReport, MemoryItem, MemoryList,
                      SessionCreated, SessionView)
from .sessions import Session, SessionStore
from .settings import Settings

log = logging.getLogger("shopeasy.api")
STATIC_FOLDER = Path(__file__).resolve().parent.parent / "static"


def create_app(settings: Settings | None = None, llm_client=None, mcp_target: Any = shop_mcp_server,
               embedder=None) -> FastAPI:
    """
    A factory instead of a global `app`: tests build an app with a fake LLM and small
    limits; run_api.py builds the real one. Nothing is shared between them.
    embedder (example 17): tests pass HashingEmbedder(); None = OllamaEmbedder from .env.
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
            app.state.summarizer = ConversationSummarizer(llm)
            app.state.memory = build_memory(settings, llm, embedder)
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

    def current_user(x_user_id: str | None = Header(default=None, pattern=USER_ID_PATTERN)) -> str | None:
        """Example 17. None = anonymous. DEMO ONLY, see the top of this file."""
        return x_user_id

    def require_user(user_id: str | None = Depends(current_user)) -> str:
        if user_id is None:
            raise HTTPException(401, "user_required: send the X-User-Id header")
        if app.state.memory is None:
            raise HTTPException(503, "memory_off: long-term memory is not configured (MEMORY_DB)")
        return user_id

    def check_owner(session: Session, user_id: str | None) -> None:
        if session.user_id != user_id:                    # someone else's session id, or anonymous <-> user
            raise HTTPException(403, "forbidden: this session belongs to another user")

    # ------------------------------------------------ shared steps of /chat and /chat/stream
    def open_session(request: Request, body: ChatRequest, user_id: str | None) -> Session:
        client = request.client.host if request.client else "unknown"
        app.state.rate_limiter.check(client)              # behind a proxy: use X-Forwarded-For, set by YOUR proxy
        if body.session_id is None:
            return app.state.sessions.create(user_id)
        session = app.state.sessions.get(body.session_id)
        if session is None:
            raise HTTPException(404, "session_not_found: unknown or expired session; create a new one")
        check_owner(session, user_id)
        return session

    async def run_agent(session: Session, message: str, on_event=None) -> tuple[ServiceReply, list[dict], int]:
        """Returns (reply, turns that fell out of the window, number of memories used)."""
        memory: LongTermMemory | None = app.state.memory
        dropped: list[dict] = []
        async with session.lock:                          # one message at a time per session
            memories = []
            if memory and session.user_id:                # example 17: recall BEFORE the run
                found = await anyio.to_thread.run_sync(memory.recall, session.user_id, message)
                memories = [m.text for m in found]
            async with app.state.concurrency.slot():      # at most N runs in the whole service
                reply = await app.state.service.answer(message, conversation=list(session.turns),
                                                       on_event=on_event, memories=memories,
                                                       summary=session.summary)
            if reply.ok:                                  # failed turns would only confuse later answers
                dropped = app.state.sessions.add_turn(session, message, reply.text)
        app.state.metrics.record_answer(reply.seconds, reply.problem)
        return reply, dropped, len(memories)

    async def after_reply(session: Session, message: str, reply: ServiceReply, dropped: list[dict]) -> None:
        """
        Example 17: the slow, optional work, done AFTER the customer has the answer.
        Never raises: a failure here must not turn a good reply into an error.
        """
        if not reply.ok:
            return
        try:
            if dropped:
                async with session.lock:                  # the next message waits for the new summary
                    session.summary = await anyio.to_thread.run_sync(app.state.summarizer.update,
                                                                     session.summary, dropped)
            memory: LongTermMemory | None = app.state.memory
            if memory and session.user_id:
                report = await anyio.to_thread.run_sync(memory.remember, session.user_id, message, reply.text)
                if report.added or report.updated or report.forgotten or report.pii_removed:
                    log.info("memory %s: +%d ~%d -%d, pii removed: %s", session.user_id, len(report.added),
                             len(report.updated), len(report.forgotten), report.pii_removed or "none")
        except Exception:                                 # noqa: BLE001
            log.exception("after_reply failed")

    def to_response(session: Session, reply: ServiceReply, memories_used: int = 0) -> ChatResponse:
        return ChatResponse(session_id=session.session_id, reply=reply.text, ok=reply.ok, problem=reply.problem,
                            llm_calls=reply.llm_calls, cache_hits=reply.cache_hits, tokens=reply.tokens,
                            seconds=reply.seconds, memories_used=memories_used)

    # ------------------------------------------------ routes
    @app.get("/", include_in_schema=False)
    async def chat_page():
        return FileResponse(STATIC_FOLDER / "index.html")

    @app.post("/sessions", response_model=SessionCreated, status_code=201, dependencies=protected)
    async def create_session(request: Request, user_id: str | None = Depends(current_user)):
        app.state.rate_limiter.check(request.client.host if request.client else "unknown")
        return SessionCreated(session_id=app.state.sessions.create(user_id).session_id)

    @app.get("/sessions/{session_id}", response_model=SessionView, dependencies=protected)
    async def read_session(session_id: str, user_id: str | None = Depends(current_user)):
        session = app.state.sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "session_not_found: unknown or expired session")
        check_owner(session, user_id)
        return SessionView(session_id=session_id, turns=session.turns, summary=session.summary)

    @app.delete("/sessions/{session_id}", status_code=204, dependencies=protected)
    async def delete_session(session_id: str, user_id: str | None = Depends(current_user)):
        session = app.state.sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "session_not_found: unknown or expired session")
        check_owner(session, user_id)
        app.state.sessions.delete(session_id)
        return Response(status_code=204)

    @app.post("/chat", response_model=ChatResponse, dependencies=protected)
    async def chat(body: ChatRequest, request: Request, background: BackgroundTasks,
                   user_id: str | None = Depends(current_user)):
        session = open_session(request, body, user_id)
        reply, dropped, used = await run_agent(session, body.message)
        background.add_task(after_reply, session, body.message, reply, dropped)   # runs after the response
        return to_response(session, reply, used)

    @app.post("/chat/stream", dependencies=protected)
    async def chat_stream(body: ChatRequest, request: Request, user_id: str | None = Depends(current_user)):
        """
        Server-Sent Events. Each event is two lines and a blank line:
            event: tool_call
            data: {"tool": "get_order_status", "arguments": {"order_id": "ORD-100001"}}

        Events: session, thinking, tool_call, tool_result, answer, error, done.
        Problems found BEFORE the stream starts (429, 404, 401) are normal HTTP errors.
        """
        session = open_session(request, body, user_id)   # may raise 429 / 404 / 403 as a normal response
        queue: asyncio.Queue = asyncio.Queue()

        async def work() -> None:
            try:
                reply, dropped, used = await run_agent(session, body.message, on_event=lambda e: queue.put_nowait(e))
                queue.put_nowait({"type": "answer", **to_response(session, reply, used).model_dump()})
                await after_reply(session, body.message, reply, dropped)   # the customer already sees the answer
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

    # ------------------------------------------------ example 17: the customer's own memory controls
    @app.get("/me/memories", response_model=MemoryList, dependencies=protected)
    async def my_memories(user_id: str = Depends(require_user)):
        found = await anyio.to_thread.run_sync(app.state.memory.memories, user_id)
        return MemoryList(user_id=user_id, memories=[MemoryItem(id=m.id, text=m.text, category=m.category,
                                                                created_at=m.created_at) for m in found])

    @app.delete("/me/memories/{memory_id}", status_code=204, dependencies=protected)
    async def forget_one(memory_id: int, user_id: str = Depends(require_user)):
        if not await anyio.to_thread.run_sync(app.state.memory.forget, user_id, memory_id):
            raise HTTPException(404, "memory_not_found: no such memory for this user")   # also: another user's id
        return Response(status_code=204)

    @app.delete("/me", response_model=ForgetMeReport, dependencies=protected)
    async def forget_me(user_id: str = Depends(require_user)):
        deleted = await anyio.to_thread.run_sync(app.state.memory.forget_user, user_id)
        closed = app.state.sessions.delete_user(user_id)
        log.info("forget me: %s (%d memories, %d sessions)", user_id, deleted, closed)
        return ForgetMeReport(memories_deleted=deleted, sessions_closed=closed)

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


def build_memory(settings: Settings, llm, embedder=None) -> LongTermMemory | None:
    """Example 17. MEMORY_DB="" turns long-term memory off (the chat still works)."""
    if not settings.memory_db:
        return None
    if embedder is None:
        import os
        from memory import OllamaEmbedder
        embedder = OllamaEmbedder(os.environ["BASE_URL"], os.environ["API_KEY"], settings.embed_model)
    return LongTermMemory(MemoryStore(settings.memory_db), embedder, MemoryExtractor(llm))


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"
