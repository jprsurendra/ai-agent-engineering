"""
schemas.py: the shapes of requests and responses (Pydantic).

FastAPI uses these to validate input (a 2 MB "message" is rejected with 422 before
any code runs) and to write the API documentation at /docs automatically.
"""
from pydantic import BaseModel, ConfigDict, Field

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{16,64}$"
USER_ID_PATTERN = r"^[A-Za-z0-9_.-]{3,64}$"


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=2000, examples=["Where is my order ORD-100001?"])
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN,
                                   description="from POST /sessions or an earlier reply; empty = new session")


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    ok: bool
    problem: str = ""
    llm_calls: int = 0
    cache_hits: int = 0
    tokens: int = 0
    seconds: float = 0.0
    memories_used: int = 0                 # example 17: long-term facts given to the agent for this reply


class SessionCreated(BaseModel):
    session_id: str


class Turn(BaseModel):
    role: str
    content: str


class SessionView(BaseModel):
    session_id: str
    turns: list[Turn]
    summary: str = ""


class MemoryItem(BaseModel):
    id: int
    text: str
    category: str
    created_at: str


class MemoryList(BaseModel):
    user_id: str
    memories: list[MemoryItem]


class ForgetMeReport(BaseModel):
    memories_deleted: int
    sessions_closed: int


class ErrorBody(BaseModel):
    code: str
    message: str
