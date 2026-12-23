from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..schemas import UserIdentity


class ServiceQueryRequest(BaseModel, extra="forbid"):
    question: str = Field(min_length=1)
    thread_id: str = Field(default="default", min_length=1)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class ResolveTicketRequest(BaseModel, extra="forbid"):
    resolution_note: str = Field(min_length=1, max_length=2000)
    export_candidate_case: bool = True
    suggested_category: Literal[
        "single_hop_code", "version_conflict", "multi_hop_calc", "clarification_multi_turn",
        "acl_security", "refusal_out_of_scope",
    ] = "refusal_out_of_scope"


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
    idempotency_key: str | None = None
    resolution_note: str | None = None
    resolved_by: str | None = None
    resolved_at: str | None = None
    candidate_case_id: str | None = None


class ServiceFeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    ticket_id: str | None = None
    resolved: bool
    rating: int = Field(ge=1, le=5)
    feedback_type: Literal[
        "accurate", "inaccurate", "missing_citation", "wrong_refusal", "slow", "other"
    ]
    comment: str = Field(default="", max_length=1000)


class FeedbackRequest(ServiceFeedbackRequest):
    user: UserIdentity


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


class AuditTraceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    created_at: str
    tenant_id: str
    user_id: str
    thread_id: str
    status: str
    route_taken: str
    internal_reason: str
    mounted_tools: list[str]
    node_trace: list[str]
    tool_calls: list[dict]
    token_usage: dict[str, int]
    latency_ms: dict[str, float | int]
    llm_calls: int = 0
    steps: int = 0
    clarification_turns: int = 0
    evidence_signals: dict[str, float | bool | str | None] = Field(default_factory=dict)
    retrieved_chunks: list[dict] = Field(default_factory=list)


__all__ = [
    "AuditTraceRecord",
    "FeedbackRequest",
    "FeedbackResponse",
    "FeedbackSummary",
    "HealthResponse",
    "ResolveTicketRequest",
    "ServiceFeedbackRequest",
    "ServiceQueryRequest",
    "TicketRecord",
    "UserIdentity",
]
