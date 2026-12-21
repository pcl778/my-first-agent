from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..schemas import UserIdentity


class TicketRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    status: Literal["open", "resolved"]
    request_id: str
    tenant_id: str
    user_id: str
    thread_id: str
    reason: str
    user_query: str
    safe_summary: str
    created_at: str


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    ticket_id: str | None = None
    user: UserIdentity
    resolved: bool
    rating: int = Field(ge=1, le=5)
    feedback_type: Literal[
        "accurate", "inaccurate", "missing_citation", "wrong_refusal", "slow", "other"
    ]
    comment: str = Field(default="", max_length=1000)


class FeedbackResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feedback_id: str
    status: Literal["recorded"] = "recorded"
    created_at: str


class FeedbackSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    total: int
    resolved_rate: float | None
    avg_rating: float | None
    by_type: dict[str, int]


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    pipeline: Literal["v3"]
    corpus_docs: int
    audit_write_failures: int


__all__ = [
    "FeedbackRequest",
    "FeedbackResponse",
    "FeedbackSummary",
    "HealthResponse",
    "TicketRecord",
    "UserIdentity",
]
