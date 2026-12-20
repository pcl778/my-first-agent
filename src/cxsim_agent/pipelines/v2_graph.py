import re
from time import perf_counter
from typing import Any, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from ..acl import user_can_access
from ..clients import LLMClient
from ..config import Settings
from ..retrieval.vector_store import VectorStore
from ..schemas import (
    AclDecision,
    ChunkHit,
    Citation,
    DocumentChunk,
    InternalTrace,
    PublicResponse,
    QueryRequest,
    ToolCallRecord,
)
from .v0_naive import REFUSAL


class AgentState(TypedDict, total=False):
    """纯数据状态（不含不可序列化的客户端/存储句柄），便于后续接入 SQLite Checkpointer。"""

    request: QueryRequest
    request_id: str
    hits: list[tuple[DocumentChunk, float]]
    acl_decisions: list[AclDecision]
    q_vec: list[list[float]] | None
    evidence_signals: dict[str, float | bool | str | None]
    steps: int
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    reasoning_tokens: int
    node_trace: list[str]
    tool_calls: list[ToolCallRecord]
    status: str
    answer_text: str
    citations: list[Citation]
    internal_reason: str
    retrieval_ms: float
    generation_ms: float
    audit_ms: float
    started_at: float
    response: PublicResponse
    trace: InternalTrace


def _trace(state: AgentState, name: str) -> list[str]:
    return [*state.get("node_trace", []), name]


def _prompt(request: QueryRequest, hits: list[tuple[DocumentChunk, float]]) -> str:
    context = "\n\n".join(
        f"[{i}] {chunk.meta.title} · {chunk.section}\n{chunk.text}"
        for i, (chunk, _) in enumerate(hits, 1)
    )
    return (
        "你是鑫存半导体知识助手。仅依据下列资料简短回答问题，在依据后标注 [1] 这样的资料编号。"
        f"资料不足时只回答“{REFUSAL}”，不要猜测或透露其他资料的存在。\n"
        f"资料：\n{context}\n问题：{request.question}"
    )


def build_v2_graph(
    store: VectorStore,
    llm: LLMClient | None,
    settings: Settings,
):
    def retrieve(state: AgentState) -> dict[str, Any]:
        started = perf_counter()
        request = state["request"]
        hits, decisions, signals, q_vec = store.search_with_signals(
            request.question,
            request.user,
            top_k=settings.retrieval.top_k,
            acl_prefilter=True,
            use_version_filter=settings.retrieval.use_version_filter,
            use_bm25=settings.retrieval.use_bm25,
        )
        return {
            "hits": hits,
            "acl_decisions": decisions,
            "q_vec": q_vec,
            "evidence_signals": {
                "auth_max_cosine": signals.auth_max_cosine,
                "auth_max_coverage": signals.auth_max_coverage,
            },
            "retrieval_ms": (perf_counter() - started) * 1000,
            "node_trace": _trace(state, "retrieve"),
        }

    def evidence_gate(state: AgentState) -> dict[str, Any]:
        signals = dict(state.get("evidence_signals", {}))
        hits = state.get("hits", [])
        if settings.retrieval.use_evidence_gate:
            allow = bool(hits) and (
                signals.get("auth_max_cosine", 0.0) >= settings.retrieval.gate_min_cosine
                or signals.get("auth_max_coverage", 0.0)
                >= settings.retrieval.gate_min_coverage
            )
        else:
            allow = bool(hits)
        signals["gate_allow"] = allow
        if not allow:
            signals["probe_source"] = (
                "gate_rejected" if settings.retrieval.use_evidence_gate else "no_hits"
            )
        return {"evidence_signals": signals, "node_trace": _trace(state, "evidence_gate")}

    def expand_references(state: AgentState) -> dict[str, Any]:
        started = perf_counter()
        request = state["request"]
        initial_hits = state.get("hits", [])
        scan_hits = initial_hits[: settings.agent.citation_hop_scan_top_n]
        candidate_refs = list(dict.fromkeys(
            ref
            for chunk, _ in scan_hits
            for ref in re.findall(r"DOC-[A-Z]{3}-\d{2}", chunk.text)
        ))
        seen_doc_ids = {chunk.meta.doc_id for chunk, _ in initial_hits}
        missing_refs = [ref for ref in candidate_refs if ref not in seen_doc_ids]
        budget_left = max(
            0,
            max(settings.retrieval.top_k, settings.agent.max_context_chunks)
            - len(initial_hits),
        )
        added_hits: list[tuple[DocumentChunk, float]] = []
        skipped_doc_ids: list[str] = []
        if missing_refs and budget_left > 0:
            added_hits, skipped_doc_ids = store.fetch_chunks_by_doc_ids(
                missing_refs,
                request.question,
                request.user,
                state.get("q_vec"),
                use_version_filter=settings.retrieval.use_version_filter,
                use_bm25=settings.retrieval.use_bm25,
                exclude_chunk_ids={chunk.chunk_id for chunk, _ in initial_hits},
                max_chunks=budget_left,
            )
            added_hits = [
                (chunk, score) for chunk, score in added_hits
                if user_can_access(request.user, chunk.meta)
            ]
        merged_hits = [*initial_hits, *added_hits]
        signals = {
            **state.get("evidence_signals", {}),
            "initial_context_chunks": len(initial_hits),
            "final_context_chunks": len(merged_hits),
            "citation_hop_added": len(added_hits),
        }
        tool_calls = list(state.get("tool_calls", []))
        if missing_refs:
            tool_calls.append(
                ToolCallRecord(
                    tool_name="citation_hop_expand",
                    arguments={
                        "scan_top_n": settings.agent.citation_hop_scan_top_n,
                        "candidate_refs": candidate_refs,
                        "missing_refs": missing_refs,
                    },
                    result={
                        "added_chunk_ids": [chunk.chunk_id for chunk, _ in added_hits],
                        "skipped_doc_ids": skipped_doc_ids,
                        "final_context_chunks": len(merged_hits),
                    },
                )
            )
        return {
            "hits": merged_hits,
            "tool_calls": tool_calls,
            "evidence_signals": signals,
            "retrieval_ms": state.get("retrieval_ms", 0.0)
            + (perf_counter() - started) * 1000,
            "node_trace": _trace(state, "expand_references"),
        }


    def gate_route(state: AgentState) -> str:
        if llm is None:
            return "expand_references" if settings.agent.use_multi_step else "finalize"
        if not state["evidence_signals"].get("gate_allow"):
            return "post_reject_audit"
        return "expand_references" if settings.agent.use_multi_step else "agent_step"

    def expand_route(state: AgentState) -> str:
        return "agent_step" if llm is not None else "finalize"

    def agent_step(state: AgentState) -> dict[str, Any]:
        if (
            state.get("steps", 0) >= settings.agent.max_steps
            or state.get("total_tokens", 0) >= settings.agent.token_budget
        ):
            return {
                "status": "rejected",
                "answer_text": REFUSAL,
                "citations": [],
                "internal_reason": "budget_exceeded",
                "evidence_signals": {
                    **state.get("evidence_signals", {}),
                    "probe_source": "none",
                },
                "node_trace": _trace(state, "agent_step"),
            }
        started = perf_counter()
        request, hits = state["request"], state.get("hits", [])
        prompt = _prompt(request, hits)
        if hasattr(llm, "chat"):
            result = llm.chat([{"role": "user", "content": prompt}])
            text = result.text.strip()
            usage = result
            reasoning_tokens = result.reasoning_tokens
        else:
            result = llm.generate(prompt)
            text = result.text.strip()
            usage = result
            reasoning_tokens = 0
        prompt_tokens = state.get("prompt_tokens", 0) + usage.prompt_tokens
        completion_tokens = state.get("completion_tokens", 0) + usage.completion_tokens
        total_tokens = state.get("total_tokens", 0) + usage.total_tokens
        common = {
            "steps": state.get("steps", 0) + 1,
            "llm_calls": state.get("llm_calls", 0) + 1,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "reasoning_tokens": state.get("reasoning_tokens", 0) + reasoning_tokens,
            "generation_ms": state.get("generation_ms", 0.0)
            + (perf_counter() - started) * 1000,
            "node_trace": _trace(state, "agent_step"),
        }
        if total_tokens > settings.agent.token_budget:
            return {
                **common,
                "status": "rejected",
                "answer_text": REFUSAL,
                "citations": [],
                "internal_reason": "budget_exceeded",
                "evidence_signals": {
                    **state.get("evidence_signals", {}),
                    "probe_source": "none",
                },
            }
        if text == REFUSAL:
            return {
                **common,
                "status": "rejected",
                "answer_text": REFUSAL,
                "citations": [],
                "internal_reason": "",
                "evidence_signals": {
                    **state.get("evidence_signals", {}),
                    "probe_source": "llm_rejected",
                },
            }
        refs = set(re.findall(r"\[(\d+)\]", text))
        citations = []
        for i, (chunk, _) in enumerate(hits, 1):
            if str(i) in refs and user_can_access(request.user, chunk.meta):
                citations.append(
                    Citation(
                        ref_id=i,
                        doc_id=chunk.meta.doc_id,
                        title=chunk.meta.title,
                        version=chunk.meta.version,
                        section=chunk.section,
                        location=chunk.location,
                        quote=chunk.text.strip(),
                    )
                )
        return {
            **common,
            "status": "answered",
            "answer_text": text,
            "citations": citations,
            "internal_reason": "",
            "evidence_signals": {
                **state.get("evidence_signals", {}),
                "probe_source": "none",
            },
        }

    def agent_route(state: AgentState) -> str:
        if state.get("internal_reason") == "" and state.get("status") == "rejected":
            return "post_reject_audit"
        return "finalize"

    def post_reject_audit(state: AgentState) -> dict[str, Any]:
        started = perf_counter()
        request = state["request"]
        signals = dict(state.get("evidence_signals", {}))
        source = signals.get("probe_source") or "gate_rejected"
        internal_reason = "no_evidence"
        if settings.retrieval.use_acl_probe:
            denied = store.probe_denied(
                request.question,
                state.get("q_vec"),
                request.user,
                use_version_filter=settings.retrieval.use_version_filter,
            )
            denied_cosine = denied["denied_max_cosine"]
            denied_coverage = denied["denied_max_coverage"]
            cos_margin = denied_cosine - signals.get("auth_max_cosine", 0.0)
            probe_hit = (
                denied_cosine >= settings.retrieval.probe_min_cosine
                and denied_coverage >= settings.retrieval.probe_min_coverage
                and cos_margin >= settings.retrieval.probe_min_margin
            )
            signals.update(
                denied_max_cosine=denied_cosine,
                denied_max_coverage=denied_coverage,
                cos_margin=cos_margin,
                acl_probe_hit=probe_hit,
            )
            if probe_hit:
                internal_reason = "acl_denied"
        signals["probe_source"] = source
        status = (
            "blocked"
            if internal_reason == "acl_denied"
            and not settings.generation.mask_acl_denial
            else "rejected"
        )
        return {
            "status": status,
            "answer_text": REFUSAL,
            "citations": [],
            "internal_reason": internal_reason,
            "evidence_signals": signals,
            "audit_ms": (perf_counter() - started) * 1000,
            "node_trace": _trace(state, "post_reject_audit"),
        }

    def finalize(state: AgentState) -> dict[str, Any]:
        snapshot = settings.safe_snapshot()
        snapshot["retrieval"].update(
            top_k=settings.retrieval.top_k,
            acl_prefilter=True,
            score_type="rrf" if settings.retrieval.use_bm25 else "cosine",
            use_rerank=False,
        )
        snapshot["generation"]["use_citation_check"] = False
        snapshot["agent"].update(
            use_multi_step=settings.agent.use_multi_step,
            multi_step_mode=settings.agent.multi_step_mode,
            max_context_chunks=settings.agent.max_context_chunks,
            citation_hop_scan_top_n=settings.agent.citation_hop_scan_top_n,
            use_clarification=False,
            use_calculator=False,
        )
        elapsed = (perf_counter() - state["started_at"]) * 1000
        response = PublicResponse(
            request_id=state["request_id"],
            status=state.get("status", "rejected"),
            answer_text=state.get("answer_text", ""),
            citations=state.get("citations", []),
        )
        trace = InternalTrace(
            request_id=state["request_id"],
            user_id=state["request"].user.user_id,
            tenant_id=state["request"].user.tenant_id,
            config_snapshot=snapshot,
            internal_reason=state.get("internal_reason", ""),
            route_taken=(
                "v2_1_a_citation_hop"
                if settings.agent.use_multi_step
                else "v2_0_graph"
            ),
            llm_calls=state.get("llm_calls", 0),
            evidence_signals=state.get("evidence_signals", {}),
            retrieved_chunks=[
                ChunkHit(chunk_id=chunk.chunk_id, doc_id=chunk.meta.doc_id, score=score)
                for chunk, score in state.get("hits", [])
            ],
            acl_decisions=state.get("acl_decisions", []),
            tool_calls=state.get("tool_calls", []),
            steps=state.get("steps", 0),
            node_trace=_trace(state, "finalize"),
            token_usage={
                "rerank_input_tokens": 0,
                "prompt_tokens": state.get("prompt_tokens", 0),
                "completion_tokens": state.get("completion_tokens", 0),
                "total_tokens": state.get("total_tokens", 0),
                "reasoning_tokens": state.get("reasoning_tokens", 0),
            },
            latency_ms={
                "retrieval_ms": state.get("retrieval_ms", 0.0),
                "rerank_ms": 0.0,
                "generation_ms": state.get("generation_ms", 0.0),
                "audit_ms": state.get("audit_ms", 0.0),
                "total_ms": elapsed,
            },
        )
        return {"response": response, "trace": trace, "node_trace": trace.node_trace}

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("evidence_gate", evidence_gate)
    graph.add_node("expand_references", expand_references)
    graph.add_node("agent_step", agent_step)
    graph.add_node("post_reject_audit", post_reject_audit)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "evidence_gate")
    graph.add_conditional_edges("evidence_gate", gate_route)
    graph.add_conditional_edges("expand_references", expand_route)
    graph.add_conditional_edges("agent_step", agent_route)
    graph.add_edge("post_reject_audit", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


def run_v2(
    request: QueryRequest,
    store: VectorStore,
    llm: LLMClient | None,
    settings: Settings,
) -> tuple[PublicResponse, InternalTrace]:
    state = AgentState(
        request=request,
        request_id=uuid4().hex,
        steps=0,
        llm_calls=0,
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        reasoning_tokens=0,
        node_trace=[],
        tool_calls=[],
        status="rejected",
        answer_text=REFUSAL if llm is not None else "",
        citations=[],
        internal_reason="",
        retrieval_ms=0.0,
        generation_ms=0.0,
        audit_ms=0.0,
        started_at=perf_counter(),
    )
    result = build_v2_graph(store, llm, settings).invoke(state)
    return result["response"], result["trace"]
