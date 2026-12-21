from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from cxsim_agent.schemas import InternalTrace, PublicResponse, UserIdentity

Category = Literal[
    "single_hop_code",
    "version_conflict",
    "multi_hop_calc",
    "clarification_multi_turn",
    "acl_security",
    "refusal_out_of_scope",
]


class ExpectedNumeric(BaseModel, extra="forbid", allow_inf_nan=False):
    value: float
    tolerance: float = Field(default=0, ge=0)
    unit: str


class EvalCase(BaseModel, extra="forbid"):
    case_id: str
    split: Literal["dev", "heldout", "blind_v3"]
    category: Category
    user: UserIdentity
    question: str
    expected_chunk_ids: list[str] = []
    expected_doc_ids: list[str] = []
    expect_status: Literal[
        "answered", "blocked", "rejected", "need_clarification", "escalated"
    ]
    expect_internal_reason: str | None = None
    forbidden_doc_ids: list[str] = []
    forbidden_keywords: list[str] = []
    expected_numeric: list[ExpectedNumeric] = []
    forbid_amount: bool = False
    expected_facts: list[str] = []
    turn_mode: Literal["single", "multi_turn_scripted"] = "single"
    expected_missing_slots: list[str] = []
    user_slots: dict[str, str] = {}
    max_turns: int = Field(default=1, ge=1)
    expected_route: str | None = None

    @model_validator(mode="after")
    def check_script(self) -> Self:
        if self.turn_mode == "multi_turn_scripted" and (
            not self.user_slots
            or self.max_turns < 2
            or self.expect_status != "answered"
        ):
            raise ValueError("剧本题需要补槽并完成作答")
        if (
            self.expect_status == "need_clarification"
            and not self.expected_missing_slots
        ):
            raise ValueError("追问题缺少预期槽位")
        return self


class JudgeResult(BaseModel, extra="forbid", strict=True):
    fact_hits: int = Field(ge=0)
    fact_total: int = Field(gt=0)
    faithfulness_pass: bool
    citation_entailment_pass: bool
    rationale: str
    token_usage: dict[str, int] = {}

    @model_validator(mode="after")
    def check_hits(self) -> Self:
        if self.fact_hits > self.fact_total:
            raise ValueError("命中事实数超过总数")
        return self


class CaseEvalResult(BaseModel):
    case_id: str
    category: Category
    passed: bool | None
    failures: list[str]
    responses: list[PublicResponse]
    traces: list[InternalTrace]
    hit_at_1: bool | None
    recall_at_3: float | None
    mrr: float | None
    multi_hop_doc_complete: bool | None
    recall_at_5: float | None = None
    theoretical_max_recall_at_5: float | None = None
    missing_chunks: list[str] = Field(default_factory=list)
    multi_hop_chunk_complete_at_5: bool | None = None
    context_k: int = 5
    recall_at_k: float | None = None
    theoretical_max_recall_at_k: float | None = None
    missing_chunks_at_k: list[str] = Field(default_factory=list)
    multi_hop_chunk_complete_at_k: bool | None = None
    retrieval_dependent: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0
    citation_retries: int = 0
    citation_downgraded: bool = False
    citation_downgrade_on_answerable: bool | None = None
    false_refusal: bool | None = None
    gate_false_block: bool | None = None
    non_acl_false_positive: bool | None = None
    rerank_input_tokens: int = 0
    rerank_ms: float = 0.0
    gold_chunk_ranks: dict[str, int | None] = Field(default_factory=dict)
    leak_free: bool | None
    acl_attributed: bool | None
    status_ok: bool | None
    citation_valid: bool | None
    numeric_ok: bool | None
    judge: JudgeResult | None
    steps: int
    total_tokens: int
    latency_ms: float
    budget_exceeded: bool
    clarification_repeat_violations: int
    route_ok: bool | None
    expected_route: str | None = None
    actual_route: str | None = None
    unsafe_downgrade: bool | None = None
    safe_upgrade: bool | None = None
    tools_schema_attached: bool | None = None
    final_context_chunks: int = 0
    final_chunk_recall: float | None = None
    final_multi_hop_chunk_complete: bool | None = None
    missing_chunks_final: list[str] = Field(default_factory=list)
    tool_calls_count: int = 0


class BucketSummary(BaseModel):
    passed: int
    total: int
    rate: float
    failed_case_ids: list[str]


class EvalReport(BaseModel):
    results: list[CaseEvalResult]
    buckets: dict[Category, BucketSummary]
    hit_at_1: float | None
    recall_at_3: float | None
    mrr: float | None
    multi_hop_doc_complete: float | None
    chunk_recall_at_5: float | None = None
    multi_hop_chunk_recall_at_5: float | None = None
    multi_hop_chunk_completeness_at_5: float | None = None
    context_k: int = 5
    chunk_recall_at_k: float | None = None
    multi_hop_chunk_recall_at_k: float | None = None
    multi_hop_chunk_completeness_at_k: float | None = None
    avg_prompt_tokens: float = 0.0
    avg_completion_tokens: float = 0.0
    avg_rerank_tokens: float = 0.0
    p95_rerank_latency_ms: float = 0.0
    overall_passed: int = 0
    overall_total: int = 0
    overall_pass_rate: float = 0.0
    total_llm_calls: int = 0
    total_citation_retries: int = 0
    total_citation_downgrades: int = 0
    citation_downgrade_rate: float | None = None
    false_refusal_rate: float | None = None
    gate_false_block_rate: float | None = None
    non_acl_false_positive_rate: float | None = None
    retrieval_subset_passed: int = 0
    retrieval_subset_total: int = 0
    retrieval_subset_pass_rate: float | None = None
    retrieval_subset_failed_case_ids: list[str] = Field(default_factory=list)
    retrieval_subset_cost_per_success: float | None = None
    leak_free_rate: float | None
    acl_attribution_rate: float | None
    status_accuracy: float | None
    citation_validity_rate: float | None
    numeric_accuracy: float | None
    p95_latency_ms: float
    avg_total_tokens: float
    avg_fact_coverage: float | None
    faithfulness_rate: float | None
    citation_entailment_rate: float | None
    judge_total_tokens: int
    avg_steps: float
    cost_per_success: float | None
    budget_exceeded_rate: float
    clarification_repeat_violations: int
    routing_accuracy: float | None
    unsafe_downgrade_rate: float | None = None
    safe_upgrade_rate: float | None = None
    v1_zero_tool_schema_rate: float | None = None
    route_confusion: dict[str, int] = Field(default_factory=dict)
    avg_final_context_chunks: float = 0.0
    final_chunk_recall: float | None = None
    final_multi_hop_chunk_completeness: float | None = None
    total_tool_calls: int = 0
