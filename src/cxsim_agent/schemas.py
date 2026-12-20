from datetime import date
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator


class UserIdentity(BaseModel, frozen=True, str_min_length=1):
    user_id: str
    tenant_id: str
    groups: tuple[str, ...] = ()


class DocumentMeta(BaseModel, frozen=True, extra="forbid", str_min_length=1):
    doc_id: str
    title: str
    version: str
    doc_status: Literal["active", "deprecated"]
    policy_id: str
    effective_date: date
    effective_to: date | None = None
    supersedes: str | None = None
    acl_tenant: str
    visibility: Literal["tenant_public", "restricted"] = "restricted"
    acl_groups: tuple[str, ...] = ()
    acl_users: tuple[str, ...] = ()
    acl_deny: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_interval(self) -> Self:
        if self.doc_status == "active":
            if self.effective_to is not None:
                raise ValueError("active documents must have no end date")
        elif self.effective_to is None or self.effective_to <= self.effective_date:
            raise ValueError("deprecated documents require an end date after the start")
        return self


class DocumentChunk(BaseModel, frozen=True):
    chunk_id: str
    meta: DocumentMeta
    section: str
    location: str
    text: str


class Citation(BaseModel, extra="forbid"):
    ref_id: int = Field(ge=1)
    doc_id: str
    title: str
    version: str
    section: str
    location: str
    quote: str


class QueryRequest(BaseModel):
    question: str
    user: UserIdentity
    thread_id: str


class PublicResponse(BaseModel, extra="forbid"):
    request_id: str
    status: Literal[
        "answered", "blocked", "rejected", "need_clarification", "escalated"
    ]
    answer_text: str
    citations: list[Citation] = Field(default_factory=list)
    missing_slots: list[str] = Field(default_factory=list)


class ChunkHit(BaseModel):
    chunk_id: str
    doc_id: str
    score: float


class AclDecision(BaseModel):
    chunk_id: str
    doc_id: str
    allowed: bool


class ToolCallRecord(BaseModel):
    tool_name: str
    arguments: dict
    result: object = None


class InternalTrace(BaseModel):
    request_id: str
    user_id: str
    tenant_id: str
    config_snapshot: dict
    internal_reason: str = ""
    route_taken: str = ""
    llm_calls: int = 0
    evidence_signals: dict[str, float | bool | str | None] = Field(default_factory=dict)
    retrieved_chunks: list[ChunkHit] = Field(default_factory=list)
    reranked_candidate_ids: list[str] = Field(default_factory=list)
    acl_decisions: list[AclDecision] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    node_trace: list[str] = Field(default_factory=list)
    steps: int = 0
    clarification_turns: int = 0
    token_usage: dict = Field(default_factory=dict)
    latency_ms: dict = Field(default_factory=dict)
    citation_retries: int = 0
    citation_downgraded: bool = False
    citation_errors: list[str] = Field(default_factory=list)
