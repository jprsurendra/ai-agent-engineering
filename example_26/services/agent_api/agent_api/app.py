"""
app.py: agent-api of the platform: the customer's side (part 1).

    POST   /v1/sessions                      start a conversation            -> {"session_id"}
    POST   /v1/sessions/{id}/messages        {"message"} -> {"reply", "request_id", "tools", "guard"}
    GET    /v1/sessions/{id}                 the turns (stored redacted)
    PUT    /v1/memory/consent                {"consent": true|false} (false also deletes memories)
    GET    /v1/memory                        what is remembered about me
    DELETE /v1/memory                        forget me: memories, consent, sessions, turns
    GET    /v1/refunds                       my refunds and their status (part 2)
    GET    /health/live, /health/ready       as in example 25

STAFF (part 2), identified by their own X-API-Key (AGENT_STAFF_KEYS):
    GET    /v1/staff/refunds                 the approval queue
    GET    /v1/staff/refunds/{id}            open one (recorded: you must see what you approve)
    POST   /v1/staff/refunds/{id}/decision   {"decision": "approve"|"reject", "amount", "note"}
    POST   /v1/staff/analytics               {"question"}: forwarded to the analytics service (part 3),
                                             which runs model-written pandas code in its own locked box
    409 not waiting / not opened first, 422 wrong amount or a rejection without a note.

The caller is a CUSTOMER, identified by X-API-Key (only sha256 hashes are configured). The
customer id goes to mcp-server as a header; the model never chooses it. Another customer's
session id answers 404, exactly like an unknown one.

Errors a caller can act on, never a stack trace: 401 key, 404 session, 422 body or a message
the input guard refuses (with the reason code), 503 model or MCP server down.
"""
import hashlib
import hmac
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx2
import threading

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from .agent import ModelUnavailable, SupportAgent
from .guards.input_guard import InputRejected, parse_message
from .logs import REQUEST_ID, request_id_from
from .graphkit import ConcurrentRunError, ThreadStateError
from .refund_flow import RefundFlow, wait_and_recover
from .store import Store
from .settings import Settings
from .tools import McpTools, ToolsUnavailable

log = logging.getLogger("agent_api")


class MessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)        # the input guard applies the real limits


class ConsentRequest(BaseModel):
    consent: bool


class AnalyticsRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class DecisionRequest(BaseModel):
    decision: str
    amount: int
    note: str = ""


def root_errors(error: BaseException) -> list[BaseException]:
    """anyio wraps errors from inside the MCP client in ExceptionGroups: find the real ones."""
    if isinstance(error, BaseExceptionGroup):
        return [leaf for inner in error.exceptions for leaf in root_errors(inner)]
    return [error]


def create_app(settings: Settings) -> FastAPI:
    customers = settings.customers_by_hash()
    staff = settings.staff_by_hash()
    mcp_health = settings.mcp_url.rsplit("/mcp", 1)[0] + "/health/ready"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        model = AsyncOpenAI(base_url=settings.model_base_url, api_key=settings.model_api_key.get_secret_value(),
                            timeout=settings.model_timeout_seconds, max_retries=0)
        tools = McpTools(settings.mcp_url, settings.mcp_token.get_secret_value(), settings.mcp_timeout_seconds)
        canary = settings.canary.get_secret_value() or "cnry-" + secrets.token_hex(8)
        app.state.agent = SupportAgent(model, settings.model_name, tools, canary, settings.max_steps,
                                       settings.model_provider, settings.trace_content)
        app.state.store = Store(Path(settings.data_dir) / "agent.db")
        app.state.refunds = RefundFlow(tools, app.state.store, str(Path(settings.data_dir) / "refunds.db"),
                                       settings.refund_auto_limit, settings.crash_at)
        threading.Thread(target=wait_and_recover, args=(app.state.refunds,), daemon=True).start()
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

    def customer(x_api_key: str = Header(default="")) -> str:
        given = hashlib.sha256(x_api_key.encode()).hexdigest()
        found = [c for h, c in customers.items() if hmac.compare_digest(given, h)]
        if not x_api_key or not found:
            raise HTTPException(status_code=401, detail="missing or unknown API key")
        return found[0]

    def own_session(session_id: str, request: Request, customer_id: str) -> None:
        if not request.app.state.store.owns(session_id, customer_id):
            raise HTTPException(status_code=404, detail="no such session")

    @app.post("/v1/sessions", status_code=201)
    async def new_session(request: Request, customer_id: str = Depends(customer)):
        return {"session_id": request.app.state.store.new_session(customer_id)}

    @app.get("/v1/sessions/{session_id}")
    async def get_session(session_id: str, request: Request, customer_id: str = Depends(customer)):
        own_session(session_id, request, customer_id)
        return {"session_id": session_id, "turns": request.app.state.store.transcript(session_id)}

    @app.post("/v1/sessions/{session_id}/messages")
    async def message(session_id: str, body: MessageRequest, request: Request,
                      customer_id: str = Depends(customer)):
        store = request.app.state.store
        own_session(session_id, request, customer_id)
        try:
            clean = parse_message(customer_id, body.message)            # normalise, refuse hidden text
        except InputRejected as error:
            log.warning("input refused", extra={"reason": error.reason})
            raise HTTPException(status_code=422, detail=f"message refused: {error.reason}") from None
        flow = request.app.state.refunds

        async def request_refund(args: dict) -> str:
            order_id = str(args.get("order_id", "")).strip().upper()
            try:
                state = await run_in_threadpool(flow.start, customer_id, order_id, str(args.get("reason", "")))
            except ValidationError:
                return "order_id must look like ORD-123456"
            return refund_text(state)
        local = {"request_refund": request_refund}
        if store.has_consent(customer_id):
            async def remember(args: dict) -> str:
                return store.remember(customer_id, str(args.get("preference", "")))
            local["remember_preference"] = remember
        try:
            reply = await request.app.state.agent.ask(customer_id, clean.text,
                                                      store.history(session_id, settings.history_turns),
                                                      store.memories(customer_id), local)
        except BaseException as error:                     # noqa: BLE001 - mapped below, re-raised otherwise
            for cause in root_errors(error):
                if isinstance(cause, ModelUnavailable):
                    log.warning("model unavailable: %s", cause)
                    raise HTTPException(503, detail="the model server is not available") from None
                if isinstance(cause, ToolsUnavailable):
                    log.warning("%s", cause)
                    raise HTTPException(503, detail="the order system (MCP server) is not available") from None
            raise
        blocked = bool({"canary_leak", "prompt_leak", "unsupported_amount"} & set(reply.guard))
        store.add_turns(session_id, clean.text, reply.answer, in_context=not blocked)
        log.info("answered", extra={"steps": len(reply.steps), "tools": [s["tool"] for s in reply.steps],
                                    "guard": reply.guard, "malformed": reply.malformed})
        return {"request_id": REQUEST_ID.get(), "reply": reply.answer,
                "tools": [s["tool"] for s in reply.steps], "guard": reply.guard}

    @app.get("/v1/refunds")
    async def my_refunds(request: Request, customer_id: str = Depends(customer)):
        flow = request.app.state.refunds
        states = [flow.state(r) for r in request.app.state.store.refunds_of(customer_id)]
        return {"refunds": [{"refund_id": s.refund_id, "order_id": s.order_id, "status": s.status,
                             "amount": s.amount, "note": s.note} for s in states if s]}

    def staff_member(x_api_key: str = Header(default="")) -> str:
        given = hashlib.sha256(x_api_key.encode()).hexdigest()
        found = [m for h, m in staff.items() if hmac.compare_digest(given, h)]
        if not x_api_key or not found:
            raise HTTPException(status_code=401, detail="missing or unknown staff key")
        return found[0]

    @app.get("/v1/staff/refunds")
    async def queue(request: Request, staff_id: str = Depends(staff_member)):
        return {"waiting": request.app.state.refunds.waiting()}

    @app.get("/v1/staff/refunds/{refund_id}")
    async def open_refund(refund_id: str, request: Request, staff_id: str = Depends(staff_member)):
        try:
            return request.app.state.refunds.view(refund_id, staff_id)
        except KeyError:
            raise HTTPException(404, detail="no such refund") from None

    @app.post("/v1/staff/refunds/{refund_id}/decision")
    async def decide(refund_id: str, body: DecisionRequest, request: Request, staff_id: str = Depends(staff_member)):
        try:
            state = await run_in_threadpool(request.app.state.refunds.decide, refund_id, staff_id, body.model_dump())
        except (PermissionError, ThreadStateError) as error:
            raise HTTPException(409, detail=str(error)) from None
        except ConcurrentRunError:                        # another decision was saved first
            raise HTTPException(409, detail="another decision was saved first") from None
        except ValidationError as error:
            raise HTTPException(422, detail="; ".join(e["msg"] for e in error.errors())) from None
        except ValueError as error:
            raise HTTPException(422, detail=str(error)) from None
        log.info("refund decided", extra={"refund_id": refund_id, "status": state.status})
        return {"refund_id": refund_id, "status": state.status, "payment": state.payment}

    @app.post("/v1/staff/analytics")
    async def analytics(body: AnalyticsRequest, request: Request, staff_id: str = Depends(staff_member)):
        if not settings.analytics_url:
            raise HTTPException(503, detail="the analytics service is not configured")
        request.app.state.store.audit(staff_id, "analytics_question", None, body.question)
        try:
            response = await request.app.state.http.post(
                f"{settings.analytics_url.rstrip('/')}/v1/ask", json={"question": body.question},
                headers={"X-Request-ID": REQUEST_ID.get()}, timeout=settings.analytics_timeout_seconds)
        except httpx2.HTTPError:
            raise HTTPException(503, detail="the analytics service is not available") from None
        if response.status_code != 200:
            raise HTTPException(503, detail="the analytics service could not answer")
        return response.json()

    @app.put("/v1/memory/consent")
    async def consent(body: ConsentRequest, request: Request, customer_id: str = Depends(customer)):
        request.app.state.store.set_consent(customer_id, body.consent)
        return {"consent": body.consent}

    @app.get("/v1/memory")
    async def memory(request: Request, customer_id: str = Depends(customer)):
        store = request.app.state.store
        return {"consent": store.has_consent(customer_id), "memories": store.memories(customer_id)}

    @app.delete("/v1/memory")
    async def forget(request: Request, customer_id: str = Depends(customer)):
        return {"deleted": request.app.state.store.forget(customer_id)}

    return app


def refund_text(state) -> str:
    """What the model is told (and may repeat): status and the shop's amount."""
    if state.status == "paid":
        return f"refund {state.refund_id}: Rs {state.amount} for {state.order_id} has been paid back ({state.payment})"
    if state.status == "waiting_approval":
        return (f"refund {state.refund_id}: Rs {state.amount} for {state.order_id} is waiting for a ShopEasy "
                f"colleague's approval")
    if state.status == "not_eligible":
        return f"no refund for {state.order_id}: {state.policy}"
    if state.status == "rejected":
        return f"refund {state.refund_id} was not approved: {state.note}"
    return f"refund {state.refund_id}: {state.status} ({state.payment})"


async def model_ready(http: httpx2.AsyncClient, settings: Settings) -> str:
    """'ok' only if the model server answers AND lists our model (Ollama: pulled)."""
    try:
        response = await http.get(f"{settings.model_base_url}/models",
                                  headers={"Authorization": f"Bearer {settings.model_api_key.get_secret_value()}"})
        names = {model.get("id") for model in response.json().get("data", [])}
    except (httpx2.HTTPError, ValueError, AttributeError):
        return "down"
    return "ok" if settings.model_name in names else "model_missing"
