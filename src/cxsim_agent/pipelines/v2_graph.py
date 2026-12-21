import json
import re
import unicodedata
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, TypedDict
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from ..acl import redact_unauthorized_doc_ids, user_can_access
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
    UserIdentity,
)
from ..tools.calculator import CalculatorError, evaluate_batch
from ..tools.clarification import (
    CLARIFY_TOOLS,
    ESCALATE_TOOLS,
    ClarificationError,
    looks_like_untriggered_clarification,
    validate_clarification_args,
    validate_escalation_args,
)
from .v0_naive import REFUSAL


class AgentState(TypedDict, total=False):
    """运行状态。持久化路径只写 JSON 基本类型。"""

    request: QueryRequest
    request_id: str
    hits: list[dict[str, Any]] | list[tuple[DocumentChunk, float]]
    acl_decisions: list[dict[str, Any]] | list[AclDecision]
    q_vec: list[list[float]] | None
    evidence_signals: dict[str, float | bool | str | None]
    steps: int
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    reasoning_tokens: int
    node_trace: list[str]
    tool_calls: list[dict[str, Any]] | list[ToolCallRecord]
    status: str
    answer_text: str
    citations: list[dict[str, Any]] | list[Citation]
    internal_reason: str
    retrieval_ms: float
    generation_ms: float
    audit_ms: float
    started_at: float
    response: PublicResponse | dict[str, Any]
    response_data: dict[str, Any]
    trace: InternalTrace | dict[str, Any]
    trace_data: dict[str, Any]
    messages: list[dict[str, Any]]
    pending_tool_calls: list[dict[str, Any]]
    search_calls: int
    seen_queries: list[str]
    calc_calls: int
    seen_calcs: list[str]
    agent_added_chunks: int
    missing_slots: list[str]
    clarification_turns: int
    asked_slots: list[str]
    terminal_ready: bool
    clarify_self_checked: bool
    needs_clarify_self_check: bool
    current_question: str
    user_data: dict[str, Any]
    thread_id: str
    root_question: str
    effective_question: str
    awaiting_clarification: bool
    pending_missing_slots: list[str]
    collected_slots: dict[str, str]
    user_supplements: list[str]
    turn_history: list[dict[str, Any]]
    prior_chunk_ids: list[str]
    resumed_from_clarification: bool
    routed_path: str
    router_reasons: list[str]
    mount_calculator: bool
    mount_clarification: bool
    mount_multi_step: bool


def classify_non_acl_rejection(
    question: str, signals: dict[str, Any]
) -> Literal["no_evidence", "low_confidence", "out_of_scope"]:
    text = re.sub(r"\s+", "", question)
    if re.search(
        r"此刻|实时|(?:现在|当前|目前).*(?:温度|状态|数量|在制品|读数)|"
        r"(?:帮我|请直接|替我|^请)(?:审批|放行|付款|停机|修改)|"
        r"^(?:审批|放行|付款|停机|修改)(?!流程|制度|规定|标准|规则|条件|权限|政策|要求)", text
    ):
        return "out_of_scope"
    if re.search(r"上次说的|老样子|那个标准|那个东西|照以前|按之前", text):
        return "low_confidence"
    if (
        signals.get("probe_source") == "gate_rejected"
        and signals.get("auth_max_cosine", 1) < 0.35
        and signals.get("auth_max_coverage", 1) < 0.10
        and len(text.rstrip("？?。")) <= 8
        and not re.search(r"[A-Za-z0-9]|假|规范|制度|规定|标准|政策|办法|流程|规则|条件|权限|要求|补贴|津贴|报销", text)
    ):
        return "low_confidence"
    return "no_evidence"


def _trace(state: AgentState, name: str) -> list[str]:
    return [*state.get("node_trace", []), name]


def _norm_query(query: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", query).casefold().split())


CALC_TOOLS = [{
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "仅支持 + - * / 与 abs/min/max 的十进制精确运算，不支持 ** 或变量。分档比较请使用未舍入的 value，最终金额展示可通过 round_digits 按 ROUND_HALF_UP 舍入。纯概念、条款、权限或无需运算的问题请直接作答或拒答，不要调用。",
        "parameters": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array", "minItems": 1, "maxItems": 10,
                    "items": {
                        "type": "object", "additionalProperties": False,
                        "properties": {
                            "label": {"type": "string"},
                            "expression": {"type": "string"},
                            "round_digits": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": 6,
                                "description": "可选，最终展示按 ROUND_HALF_UP 保留的小数位数（0-6）；仅用于分档比较时可省略",
                            },
                        },
                        "required": ["label", "expression"],
                    },
                },
            },
            "required": ["items"],
            "additionalProperties": False,
        },
    },
}]

SEARCH_TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_knowledge",
        "description": "仅当现有资料缺少回答所需的对照表、字典、条款或关联章节时调用。资料已充足或明显超出权限/资料范围时直接作答或标准拒答，不要无谓调用。",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}]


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


def _calc_fingerprint(items: Any) -> str:
    if isinstance(items, list) and all(isinstance(it, dict) for it in items):
        normalized = [
            {
                "label": str(it.get("label", "")).strip(),
                "expression": re.sub(r"\s+", "", str(it.get("expression", ""))),
                "round_digits": it.get("round_digits"),
            }
            for it in items
        ]
        return json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return json.dumps(items, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _usage(state: AgentState, usage: Any, reasoning_tokens: int, started: float) -> dict[str, Any]:
    return {
        "steps": state.get("steps", 0) + 1,
        "llm_calls": state.get("llm_calls", 0) + 1,
        "prompt_tokens": state.get("prompt_tokens", 0) + usage.prompt_tokens,
        "completion_tokens": state.get("completion_tokens", 0) + usage.completion_tokens,
        "total_tokens": state.get("total_tokens", 0) + usage.total_tokens,
        "reasoning_tokens": state.get("reasoning_tokens", 0) + reasoning_tokens,
        "generation_ms": state.get("generation_ms", 0.0) + (perf_counter() - started) * 1000,
        "node_trace": _trace(state, "agent_step"),
    }


def _citations(request: QueryRequest, hits: list[tuple[DocumentChunk, float]], text: str) -> list[Citation]:
    refs = sorted({int(ref) for ref in re.findall(r"[\[［](\d+)[\]］]", text)})
    return [
        Citation(ref_id=i, doc_id=chunk.meta.doc_id, title=chunk.meta.title,
                 version=chunk.meta.version, section=chunk.section, location=chunk.location,
                 quote=chunk.text.strip())
        for i, (chunk, _) in enumerate(hits, 1)
        if i in refs and user_can_access(request.user, chunk.meta)
    ]


def scoped_thread_id(user: UserIdentity, thread_id: str) -> str:
    return f"{user.tenant_id}::{user.user_id}::{thread_id}"


def _json_hits(hits: list[tuple[DocumentChunk, float]]) -> list[dict[str, Any]]:
    return [
        {"chunk_id": chunk.chunk_id, "doc_id": chunk.meta.doc_id, "score": float(score)}
        for chunk, score in hits
    ]


def build_v2_graph(
    store: VectorStore,
    llm: LLMClient | None,
    settings: Settings,
    checkpointer=None,
    adaptive_router: bool = False,
):
    persistent = checkpointer is not None
    chunk_cache: dict[str, DocumentChunk] = {}
    run_cache: dict[str, Any] = {}

    def request_for(state: AgentState) -> QueryRequest:
        request = state.get("request")
        if request is not None:
            return request
        data = state["user_data"]
        question = state.get("effective_question") or state.get("current_question", "")
        return QueryRequest(question=question, user=data, thread_id=state["thread_id"])

    def hits_for(state: AgentState) -> list[tuple[DocumentChunk, float]]:
        hits = state.get("hits", [])
        if not persistent:
            return hits  # type: ignore[return-value]
        return [
            (chunk_cache[item["chunk_id"]], float(item["score"]))
            for item in hits
            if item["chunk_id"] in chunk_cache
        ]

    def persist_hits(hits: list[tuple[DocumentChunk, float]]) -> list[dict[str, Any]]:
        if not persistent:
            return hits  # type: ignore[return-value]
        for chunk, _ in hits:
            chunk_cache[chunk.chunk_id] = chunk
        return _json_hits(hits)

    def persist_models(values: list[Any]) -> list[Any]:
        if not persistent:
            return values
        return [
            value.model_dump(mode="json") if hasattr(value, "model_dump") else value
            for value in values
        ]

    def restore_models(values: list[Any], model: Any) -> list[Any]:
        if not persistent:
            return values
        return [
            value if isinstance(value, model) else model.model_validate(value)
            for value in values
        ]

    def request_input(state: AgentState) -> dict[str, Any]:
        if not persistent:
            return {}
        previous_awaiting = bool(state.get("awaiting_clarification"))
        current = state.get("current_question", "")
        if previous_awaiting:
            root = state.get("root_question", current)
            supplements = [*state.get("user_supplements", []), current]
            collected = dict(state.get("collected_slots", {}))
            missing = state.get("pending_missing_slots", [])
            collected[missing[0] if len(missing) == 1 else ",".join(missing) or "supplement"] = current
            effective = f"{root}\n用户补充信息：{'；'.join(supplements)}"
            return {
                "root_question": root, "effective_question": effective,
                "user_supplements": supplements, "collected_slots": collected,
                "asked_slots": list(state.get("asked_slots", [])),
                "clarification_turns": state.get("clarification_turns", 0),
                "turn_history": list(state.get("turn_history", [])),
                "prior_chunk_ids": list(state.get("prior_chunk_ids", [])),
                "awaiting_clarification": False, "pending_missing_slots": [],
                "seen_queries": [_norm_query(effective)],
            }
        return {
            "root_question": current, "effective_question": current,
            "user_supplements": [], "collected_slots": {}, "asked_slots": [],
            "clarification_turns": 0, "turn_history": [],
            "prior_chunk_ids": [],
            "awaiting_clarification": False, "pending_missing_slots": [],
            "seen_queries": [_norm_query(current)],
        }

    def prepare_turn(state: AgentState) -> dict[str, Any]:
        request_data = state.get("user_data", {})
        reset = {
            "steps": 0, "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "total_tokens": 0, "reasoning_tokens": 0, "node_trace": ["prepare_turn"],
            "tool_calls": [], "messages": [], "pending_tool_calls": [], "search_calls": 0,
            "calc_calls": 0, "seen_calcs": [], "agent_added_chunks": 0, "terminal_ready": False,
            "clarify_self_checked": False, "needs_clarify_self_check": False,
            "routed_path": "", "router_reasons": [], "mount_calculator": False,
            "mount_clarification": False, "mount_multi_step": False,
            "status": "rejected", "answer_text": REFUSAL if llm is not None else "",
            "citations": [], "missing_slots": [], "internal_reason": "", "retrieval_ms": 0.0,
            "generation_ms": 0.0, "audit_ms": 0.0, "hits": [], "acl_decisions": [],
            "evidence_signals": {}, "started_at": perf_counter(),
        }
        previous_awaiting = bool(state.get("awaiting_clarification"))
        return {**reset, **request_input(state), "user_data": request_data,
                "resumed_from_clarification": previous_awaiting}

    def retrieve(state: AgentState) -> dict[str, Any]:
        started = perf_counter()
        request = request_for(state)
        version_context = state.get("effective_question", request.question)
        retrieval_query = (
            state.get("root_question") or request.question
            if persistent
            else version_context
        )
        hits, decisions, signals, q_vec = store.search_with_signals(
            retrieval_query,
            request.user,
            top_k=settings.retrieval.top_k,
            acl_prefilter=True,
            use_version_filter=settings.retrieval.use_version_filter,
            use_bm25=settings.retrieval.use_bm25,
            version_context=version_context,
        )
        evidence: dict[str, float | bool | str | None] = {
            "auth_max_cosine": signals.auth_max_cosine,
            "auth_max_coverage": signals.auth_max_coverage,
        }
        prior_ids = list(state.get("prior_chunk_ids", []))
        if persistent and prior_ids and hasattr(store, "revalidate_chunks_by_ids"):
            budget_left = max(
                0,
                max(settings.retrieval.top_k, settings.agent.max_context_chunks)
                - len(hits),
            )
            reused_hits, dropped_prior = store.revalidate_chunks_by_ids(
                prior_ids,
                request.user,
                version_context=version_context,
                use_version_filter=settings.retrieval.use_version_filter,
                exclude_chunk_ids={chunk.chunk_id for chunk, _ in hits},
                max_chunks=budget_left,
            )
            reused_hits = [
                (chunk, score)
                for chunk, score in reused_hits
                if user_can_access(request.user, chunk.meta)
            ]
            hits = [*hits, *reused_hits]
            evidence["prior_chunks_reused"] = len(reused_hits)
            evidence["prior_chunks_dropped"] = len(dropped_prior)
        if persistent:
            run_cache[state["request_id"]] = q_vec
        return {
            "hits": persist_hits(hits),
            "acl_decisions": persist_models(decisions),
            "q_vec": None if persistent else q_vec,
            "evidence_signals": evidence,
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
        request = request_for(state)
        version_context = state.get("effective_question", request.question)
        retrieval_query = (
            state.get("root_question") or request.question
            if persistent
            else version_context
        )
        initial_hits = hits_for(state)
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
                retrieval_query,
                request.user,
                state.get("q_vec") if not persistent else run_cache.get(state["request_id"]),
                use_version_filter=settings.retrieval.use_version_filter,
                use_bm25=settings.retrieval.use_bm25,
                exclude_chunk_ids={chunk.chunk_id for chunk, _ in initial_hits},
                max_chunks=budget_left,
                version_context=version_context,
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
            "hits": persist_hits(merged_hits),
            "tool_calls": persist_models(tool_calls),
            "evidence_signals": signals,
            "retrieval_ms": state.get("retrieval_ms", 0.0)
            + (perf_counter() - started) * 1000,
            "node_trace": _trace(state, "expand_references"),
        }


    def route_request(state: AgentState) -> dict[str, Any]:
        from .v3_router import decide_route
        request = request_for(state)
        question = (
            state.get("root_question") or request.question
            if state.get("resumed_from_clarification")
            else state.get("effective_question", request.question)
        )
        decision = decide_route(
            question, hits_for(state), user=request.user, docs=getattr(store, "docs", ()),
            awaiting_clarification=bool(state.get("resumed_from_clarification")),
            scan_top_n=settings.agent.citation_hop_scan_top_n,
        )
        mount_calc = decision.mount_calculator and settings.agent.use_calculator
        mount_clarify = decision.mount_clarification and settings.agent.use_clarification
        mount_multi = decision.mount_multi_step and settings.agent.use_multi_step
        mounted = []
        if mount_multi and settings.agent.multi_step_mode == "agent_tool":
            mounted.append("search_knowledge")
        if mount_calc:
            mounted.append("calculate")
        if mount_clarify:
            mounted.extend(("request_clarification", "escalate_to_human"))
        signals = dict(state.get("evidence_signals", {}))
        signals.update(
            router_decision=decision.route,
            router_reasons=",".join(decision.reasons),
            mounted_tools=",".join(mounted),
            tools_schema_attached=bool(mounted),
        )
        return {
            "routed_path": decision.route, "router_reasons": list(decision.reasons),
            "mount_calculator": mount_calc,
            "mount_clarification": mount_clarify,
            "mount_multi_step": mount_multi,
            "evidence_signals": signals, "node_trace": _trace(state, "route_request"),
        }

    def adaptive_gate_route(state: AgentState) -> str:
        if not state["evidence_signals"].get("gate_allow"):
            return "post_reject_audit"
        return "route_request" if llm is not None else "finalize"

    def adaptive_route_request(state: AgentState) -> str:
        if state.get("routed_path") == "v1":
            return "agent_step"
        return (
            "expand_references"
            if state.get("mount_multi_step") and settings.agent.multi_step_mode == "citation_hop"
            else "agent_step"
        )

    def gate_route(state: AgentState) -> str:
        if adaptive_router:
            return adaptive_gate_route(state)
        agent_tool = settings.agent.use_multi_step and settings.agent.multi_step_mode == "agent_tool"
        if llm is None:
            return "finalize" if agent_tool else ("expand_references" if settings.agent.use_multi_step else "finalize")
        if not state["evidence_signals"].get("gate_allow"):
            return "post_reject_audit"
        return "agent_step" if agent_tool or not settings.agent.use_multi_step else "expand_references"

    def expand_route(state: AgentState) -> str:
        return "agent_step" if llm is not None else "finalize"

    def agent_step(state: AgentState) -> dict[str, Any]:
        if (
            state.get("steps", 0) >= settings.agent.max_steps
            or state.get("total_tokens", 0) >= settings.agent.token_budget
        ):
            return {
                "status": "rejected", "answer_text": REFUSAL, "citations": [],
                "internal_reason": "budget_exceeded",
                "needs_clarify_self_check": False,
                "evidence_signals": {**state.get("evidence_signals", {}), "probe_source": "none"},
                "node_trace": _trace(state, "agent_step"),
            }
        started = perf_counter()
        request, hits = request_for(state), hits_for(state)
        agent_mode = (
            settings.agent.use_multi_step
            and settings.agent.multi_step_mode == "agent_tool"
        ) or settings.agent.use_calculator or settings.agent.use_clarification
        if adaptive_router and state.get("routed_path") == "v1":
            prompt = _prompt(request, hits)
            result = llm.chat([{"role": "user", "content": prompt}], tools=None, tool_choice=None) if hasattr(llm, "chat") else llm.generate(prompt)
            text, usage, reasoning_tokens = result.text.strip(), result, getattr(result, "reasoning_tokens", 0)
            common = {**_usage(state, usage, reasoning_tokens, started), "needs_clarify_self_check": False}
            if common["total_tokens"] > settings.agent.token_budget:
                return {**common, "status": "rejected", "answer_text": REFUSAL, "citations": [],
                        "internal_reason": "budget_exceeded",
                        "evidence_signals": {**state.get("evidence_signals", {}), "probe_source": "none"}}
            if text == REFUSAL:
                return {**common, "status": "rejected", "answer_text": REFUSAL, "citations": [], "internal_reason": "", "evidence_signals": {**state.get("evidence_signals", {}), "probe_source": "llm_rejected"}}
            return {**common, "status": "answered", "answer_text": text, "citations": persist_models(_citations(request, hits, text)), "internal_reason": "", "evidence_signals": {**state.get("evidence_signals", {}), "probe_source": "none"}}
        if adaptive_router:
            agent_mode = True
        if agent_mode:
            messages = list(state.get("messages", []))
            signals = dict(state.get("evidence_signals", {}))
            signals.setdefault("initial_context_chunks", len(hits))
            max_ctx = max(settings.retrieval.top_k, settings.agent.max_context_chunks)
            can_search = (
                settings.agent.use_multi_step
                and settings.agent.multi_step_mode == "agent_tool"
                and state.get("search_calls", 0) < settings.agent.max_search_calls
                and len(hits) < max_ctx
                and state.get("steps", 0) + 1 < settings.agent.max_steps
            )
            can_calculate = (
                (state.get("mount_calculator") if adaptive_router else settings.agent.use_calculator)
                and state.get("calc_calls", 0) < settings.agent.max_calc_calls
                and state.get("steps", 0) + 1 < settings.agent.max_steps
            )
            can_clarify = (
                (state.get("mount_clarification") if adaptive_router else settings.agent.use_clarification)
                and state.get("clarification_turns", 0) < settings.agent.max_clarify_turns
            )
            can_escalate = state.get("mount_clarification") if adaptive_router else settings.agent.use_clarification

            active_tools = []
            if can_search:
                active_tools.extend(SEARCH_TOOLS)
            if can_calculate:
                active_tools.extend(CALC_TOOLS)
            if can_clarify:
                active_tools.extend(CLARIFY_TOOLS)
            if can_escalate:
                active_tools.extend(ESCALATE_TOOLS)
            if not messages:
                prompt = _prompt(request, hits)
                if state.get("user_supplements"):
                    prompt = (
                        "原始问题：" + state.get("root_question", request.question)
                        + "\n用户补充信息：" + "；".join(state.get("user_supplements", []))
                        + "\n已收集槽位：" + json.dumps(state.get("collected_slots", {}), ensure_ascii=False)
                        + "\n已询问过的槽位（严禁重复追问）：" + json.dumps(state.get("asked_slots", []), ensure_ascii=False)
                        + "\n请结合以上全部信息直接作答。若仍缺少其他未问过的必要条件，可继续追问，但不得重复追问已询问槽位。\n"
                        + prompt
                    )
                if can_search and can_calculate:
                    prompt += "\n若资料缺少必要的对照表、字典、条款或关联章节，可调用只读 search_knowledge 继续检索；涉及比例、折让、封顶、报销或合计等数值运算时，请调用 calculate 获取精确十进制结果。"
                elif can_search:
                    prompt += "\n若资料缺少必要的对照表、字典、条款或关联章节，可调用只读 search_knowledge 继续检索。"
                elif can_calculate:
                    prompt += "\n涉及比例、折让、封顶、报销或合计等数值运算时，请调用 calculate（可一次批量传入多项 items）获取精确十进制结果；纯概念、条款、权限或无需运算的问题请直接作答或拒答，不要调用计算器。"
                if (state.get("mount_clarification") if adaptive_router else settings.agent.use_clarification):

                    prompt += "\n条件齐全直接回答；制度明确缺少必要参数或用户输入参数非法需核对时调用 request_clarification，先给出已确定结论并附 [n]；输入非法且制度要求不出金额时不要写任何金额数字，也不要复述单价金额。仅当制度原文明确要求转人工核定/处理时调用 escalate_to_human。知识库未收录或无权访问的资料仍只回复标准拒答文本，不要误追问或误转人工。"
                messages = [{"role": "user", "content": prompt}]

            if hasattr(llm, "chat"):
                result = llm.chat(
                    messages,
                    tools=active_tools or None,
                    tool_choice="auto" if active_tools else None,
                )
                text, usage, reasoning_tokens = result.text.strip(), result, result.reasoning_tokens
            else:
                result = llm.generate(messages[-1]["content"])
                text, usage, reasoning_tokens = result.text.strip(), result, 0
            common = {**_usage(state, usage, reasoning_tokens, started), "needs_clarify_self_check": False}
            if common["total_tokens"] > settings.agent.token_budget:
                return {**common, "status": "rejected", "answer_text": REFUSAL, "citations": [],
                        "internal_reason": "budget_exceeded",
                        "evidence_signals": {**signals, "probe_source": "none"}}
            if getattr(result, "tool_calls", ()):
                calls = [
                    {"id": tc.id, "name": tc.name, "arguments": tc.arguments, "raw_arguments": tc.raw_arguments}
                    for tc in result.tool_calls
                ]
                messages.append({
                    "role": "assistant", "content": result.text,
                    "tool_calls": [{"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.raw_arguments}} for tc in result.tool_calls],
                })
                return {**common, "messages": messages, "pending_tool_calls": calls,
                        "evidence_signals": signals}
            if (
                can_clarify
                and hasattr(llm, "chat")
                and text != REFUSAL
                and not state.get("clarify_self_checked", False)
                and common["steps"] < settings.agent.max_steps
                and common["total_tokens"] < settings.agent.token_budget
                and looks_like_untriggered_clarification(text)
            ):
                messages.append({"role": "assistant", "content": text})
                messages.append({
                    "role": "user",
                    "content": (
                        "系统自检：你的草稿正在向用户要求补充或更正缺失/非法参数，但未调用 request_clarification 工具。"
                        "若当前确实缺少必要条件或输入参数非法需先核对，请立即调用 request_clarification"
                        "（填写标准 missing_slots，并保留已可确定的部分结论与 [n] 编号；若制度禁止输出金额，回复中不要出现任何金额数字）；"
                        "若问题已可完整回答且无需追问，请直接输出完整最终答复。"
                    ),
                })
                return {
                    **common,
                    "messages": messages,
                    "pending_tool_calls": [],
                    "clarify_self_checked": True,
                    "needs_clarify_self_check": True,
                    "evidence_signals": {**signals, "clarify_self_check_triggered": True},
                }
            signals.update(
                final_context_chunks=len(hits),
                agent_search_calls=state.get("search_calls", 0),
                agent_added_chunks=state.get("agent_added_chunks", 0),
                calc_calls=state.get("calc_calls", 0),
                probe_source="llm_rejected" if text == REFUSAL else "none",
            )
            if text == REFUSAL:
                return {**common, "messages": messages, "status": "rejected", "answer_text": REFUSAL,
                        "citations": [], "internal_reason": "", "evidence_signals": signals}
            return {**common, "messages": messages, "status": "answered", "answer_text": text,
                    "citations": persist_models(_citations(request, hits, text)), "internal_reason": "",
                    "evidence_signals": signals}

        prompt = _prompt(request, hits)
        if hasattr(llm, "chat"):
            result = llm.chat([{"role": "user", "content": prompt}])
            text, usage, reasoning_tokens = result.text.strip(), result, result.reasoning_tokens
        else:
            result = llm.generate(prompt)
            text, usage, reasoning_tokens = result.text.strip(), result, 0
        common = _usage(state, usage, reasoning_tokens, started)
        if common["total_tokens"] > settings.agent.token_budget:
            return {**common, "status": "rejected", "answer_text": REFUSAL, "citations": [],
                    "internal_reason": "budget_exceeded",
                    "evidence_signals": {**state.get("evidence_signals", {}), "probe_source": "none"}}
        if getattr(result, "tool_calls", ()):
            messages = list(state.get("messages", [])) or [{"role": "user", "content": prompt}]
            messages.append({
                "role": "assistant", "content": result.text,
                "tool_calls": [{
                    "id": tc.id, "type": "function",
                    "function": {"name": tc.name, "arguments": tc.raw_arguments},
                } for tc in result.tool_calls],
            })
            return {
                **common,
                "messages": messages,
                "pending_tool_calls": [
                    {"id": tc.id, "name": tc.name, "arguments": tc.arguments,
                     "raw_arguments": tc.raw_arguments}
                    for tc in result.tool_calls
                ],
            }
        if text == REFUSAL:
            return {**common, "status": "rejected", "answer_text": REFUSAL, "citations": [],
                    "internal_reason": "", "evidence_signals": {**state.get("evidence_signals", {}), "probe_source": "llm_rejected"}}
        return {**common, "status": "answered", "answer_text": text,
                "citations": persist_models(_citations(request, hits, text)), "internal_reason": "",
                "evidence_signals": {**state.get("evidence_signals", {}), "probe_source": "none"}}

    def tool_exec(state: AgentState) -> dict[str, Any]:
        started = perf_counter()
        request = request_for(state)
        hits = list(hits_for(state))
        seen = list(state.get("seen_queries", [])) or [_norm_query(state.get("effective_question", request.question))]
        seen_calcs = list(state.get("seen_calcs", []))
        records = restore_models(list(state.get("tool_calls", [])), ToolCallRecord)
        messages = list(state.get("messages", []))
        search_calls = state.get("search_calls", 0)
        calc_calls = state.get("calc_calls", 0)
        added_total = state.get("agent_added_chunks", 0)
        terminal_update: dict[str, Any] = {}
        for call in state.get("pending_tool_calls", []):
            name, arguments = call.get("name", ""), call.get("arguments", {})
            arguments = arguments if isinstance(arguments, dict) else {}
            rejected, reason, added = False, "", []
            content = ""
            result_payload: dict[str, Any]
            if name == "search_knowledge":
                query = arguments.get("query")
                if not settings.agent.use_multi_step or settings.agent.multi_step_mode != "agent_tool":
                    rejected, reason = True, "unknown_tool"
                elif not isinstance(query, str) or not query.strip():
                    rejected, reason = True, "empty_query"
                elif _norm_query(query) in seen:
                    rejected, reason = True, "duplicate_query"
                elif search_calls >= settings.agent.max_search_calls:
                    rejected, reason = True, "search_limit_reached"
                else:
                    budget_left = max(0, max(settings.retrieval.top_k, settings.agent.max_context_chunks) - len(hits))
                    if budget_left <= 0:
                        rejected, reason = True, "context_budget_full"
                    else:
                        added = store.search_subquery(
                            query, version_context=state.get("effective_question", request.question), user=request.user,
                            top_k=min(settings.agent.subquery_top_k, budget_left),
                            use_version_filter=settings.retrieval.use_version_filter,
                            use_bm25=settings.retrieval.use_bm25,
                            exclude_chunk_ids={chunk.chunk_id for chunk, _ in hits},
                        )
                        added = [(c, score) for c, score in added if user_can_access(request.user, c.meta)]
                        hits.extend(added)
                        search_calls += 1
                        seen.append(_norm_query(query))
                        added_total += len(added)
                ids = [chunk.chunk_id for chunk, _ in added]
                result_payload = {"call_index": search_calls, "added_chunk_ids": ids, "rejected": rejected,
                                  "reason": reason, "final_context_chunks": len(hits)}
                if rejected:
                    content = f"已拦截该检索请求（{reason}），未返回资料。"
                elif added:
                    content = "新增授权资料：\n" + "\n\n".join(
                        f"[{len(hits) - len(added) + i}] {chunk.meta.title} · {chunk.section}\n{chunk.text}"
                        for i, (chunk, _) in enumerate(added, 1)
                    )
                else:
                    content = "检索完成，未找到新的授权资料。"
            elif name == "calculate":
                items = arguments.get("items")
                fingerprint = _calc_fingerprint(items)
                if not (state.get("mount_calculator") if adaptive_router else settings.agent.use_calculator):
                    rejected, reason = True, "unknown_tool"
                elif fingerprint in seen_calcs:
                    rejected, reason = True, "duplicate_calc"
                elif calc_calls >= settings.agent.max_calc_calls:
                    rejected, reason = True, "calc_limit_reached"
                else:
                    try:
                        results = evaluate_batch(items)
                    except CalculatorError as exc:
                        rejected, reason = True, "invalid_expression"
                        content = f"计算请求无效（{exc}），请修正表达式后重试。"
                    else:
                        calc_calls += 1
                        seen_calcs.append(fingerprint)
                        result_payload = {"call_index": calc_calls, "results": results, "rejected": False,
                                          "reason": "", "precision": 28, "rounding": "ROUND_HALF_UP"}
                        content = json.dumps(result_payload, ensure_ascii=False)
                if rejected:
                    result_payload = {"call_index": calc_calls, "results": [], "rejected": True,
                                      "reason": reason, "precision": 28, "rounding": "ROUND_HALF_UP"}
                    if not content.startswith("计算请求无效"):
                        content = f"已拦截该计算请求（{reason}），未返回结果。"
            elif name == "request_clarification":
                if not (state.get("mount_clarification") if adaptive_router else settings.agent.use_clarification):
                    rejected, reason = True, "unknown_tool"
                elif state.get("clarification_turns", 0) >= settings.agent.max_clarify_turns:
                    rejected, reason = True, "clarify_limit_reached"
                else:
                    try:
                        slots, message = validate_clarification_args(
                            arguments, asked_slots=state.get("asked_slots", [])
                        )
                    except ClarificationError as exc:
                        rejected, reason = True, "invalid_clarification"
                        content = str(exc)
                    else:
                        citations = persist_models(_citations(request, hits, message))
                        result_payload = {"rejected": False, "reason": "", "missing_slots": slots}
                        content = "追问已收口。"
                        terminal_update = {
                            "status": "need_clarification", "answer_text": message,
                            "citations": citations, "missing_slots": slots,
                            "internal_reason": "need_clarification",
                            "clarification_turns": state.get("clarification_turns", 0) + 1,
                            "asked_slots": list(dict.fromkeys([*state.get("asked_slots", []), *slots])),
                            "awaiting_clarification": True, "pending_missing_slots": slots,
                            "prior_chunk_ids": [chunk.chunk_id for chunk, _ in hits],
                            "turn_history": [*state.get("turn_history", []), {
                                "turn": len(state.get("turn_history", [])) + 1,
                                "user": state.get("current_question", request.question),
                                "assistant": message, "missing_slots": slots,
                            }],
                            "terminal_ready": True,
                        }
                if rejected:
                    result_payload = {"rejected": True, "reason": reason, "missing_slots": []}
                    if not content:
                        content = f"已拦截该追问请求（{reason}），请修正后重试。"
            elif name == "escalate_to_human":
                if not (state.get("mount_clarification") if adaptive_router else settings.agent.use_clarification):
                    rejected, reason = True, "unknown_tool"
                else:
                    try:
                        reason_text, message = validate_escalation_args(arguments)
                    except ClarificationError as exc:
                        rejected, reason = True, "invalid_escalation"
                        content = str(exc)
                    else:
                        citations = persist_models(_citations(request, hits, message))
                        result_payload = {"rejected": False, "reason": reason_text}
                        content = "转人工已收口。"
                        terminal_update = {
                            "status": "escalated", "answer_text": message,
                            "citations": citations, "missing_slots": [],
                            "internal_reason": "escalated", "terminal_ready": True,
                        }
                if rejected:
                    result_payload = {"rejected": True, "reason": reason}
                    if not content:
                        content = f"已拦截该转人工请求（{reason}），请修正后重试。"
            else:
                rejected, reason = True, "unknown_tool"
                result_payload = {"rejected": True, "reason": reason}
                content = f"已拦截该工具请求（{reason}）。"
            records.append(ToolCallRecord(tool_name=name, arguments=arguments, result=result_payload))
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "name": name, "content": content})
            if terminal_update:
                break
        signals = {
            **state.get("evidence_signals", {}),
            "final_context_chunks": len(hits),
            "agent_search_calls": search_calls,
            "agent_added_chunks": added_total,
            "calc_calls": calc_calls,
        }
        return {"hits": persist_hits(hits), "tool_calls": persist_models(records), "messages": messages, "pending_tool_calls": [],
                "search_calls": search_calls, "seen_queries": seen, "calc_calls": calc_calls,
                "seen_calcs": seen_calcs, "agent_added_chunks": added_total,
                **terminal_update,
                "evidence_signals": signals,
                "retrieval_ms": state.get("retrieval_ms", 0.0) + (perf_counter() - started) * 1000,
                "node_trace": _trace(state, "tool_exec")}

    def agent_route(state: AgentState) -> str:
        if state.get("pending_tool_calls"):
            return "tool_exec"
        if state.get("needs_clarify_self_check"):
            return "agent_step"
        if state.get("internal_reason") == "" and state.get("status") == "rejected":
            return "post_reject_audit"
        return "finalize"

    def tool_route(state: AgentState) -> str:
        return "finalize" if state.get("terminal_ready") else "agent_step"

    def post_reject_audit(state: AgentState) -> dict[str, Any]:
        started = perf_counter()
        request = request_for(state)
        signals = dict(state.get("evidence_signals", {}))
        source = signals.get("probe_source") or "gate_rejected"
        internal_reason = "no_evidence"
        if settings.retrieval.use_acl_probe:
            version_context = state.get("effective_question", request.question)
            retrieval_query = (
                state.get("root_question") or request.question
                if persistent
                else version_context
            )
            denied = store.probe_denied(
                retrieval_query,
                run_cache.get(state["request_id"]) if persistent else state.get("q_vec"),
                request.user,
                use_version_filter=settings.retrieval.use_version_filter,
                version_context=version_context,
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
        if internal_reason != "acl_denied":
            internal_reason = classify_non_acl_rejection(request.question, signals)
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
            top_k=settings.retrieval.top_k, acl_prefilter=True,
            score_type="rrf" if settings.retrieval.use_bm25 else "cosine", use_rerank=False,
        )
        snapshot["generation"]["use_citation_check"] = False
        if adaptive_router:
            snapshot["agent"]["adaptive_router"] = True
        snapshot["agent"].pop("checkpoint_db_path", None)
        snapshot["agent"].update(
            use_multi_step=settings.agent.use_multi_step,
            multi_step_mode=settings.agent.multi_step_mode,
            max_context_chunks=settings.agent.max_context_chunks,
            max_search_calls=settings.agent.max_search_calls,
            max_calc_calls=settings.agent.max_calc_calls,
            subquery_top_k=settings.agent.subquery_top_k,
            citation_hop_scan_top_n=settings.agent.citation_hop_scan_top_n,
            use_clarification=settings.agent.use_clarification,
            max_clarify_turns=settings.agent.max_clarify_turns,
            use_calculator=settings.agent.use_calculator,
        )
        if persistent:
            snapshot["agent"].update(checkpoint_enabled=True, checkpoint_backend="sqlite")
        elapsed = (perf_counter() - state["started_at"]) * 1000
        request = request_for(state)
        citations = restore_models(list(state.get("citations", [])), Citation)
        acl_decisions = restore_models(list(state.get("acl_decisions", [])), AclDecision)
        tool_calls = restore_models(list(state.get("tool_calls", [])), ToolCallRecord)
        hits = hits_for(state)
        route = (
            "reject" if adaptive_router and state.get("status") in ("rejected", "blocked") else
            state.get("routed_path", "v2") if adaptive_router else
            "v2_3_b_sqlite_memory" if persistent else
            "v2_3_a_clarification" if settings.agent.use_clarification else
            "v2_2_calculator" if settings.agent.use_calculator else
            "v2_1_b_agent_tool" if settings.agent.use_multi_step and settings.agent.multi_step_mode == "agent_tool"
            else "v2_1_a_citation_hop" if settings.agent.use_multi_step else "v2_0_graph"
        )
        answer_text = state.get("answer_text", "")
        evidence_signals = dict(state.get("evidence_signals", {}))
        store_docs = getattr(store, "docs", None)
        if adaptive_router:
            evidence_signals.setdefault("router_decision", "reject" if state.get("status") in ("rejected", "blocked") else state.get("routed_path", "v2"))
            evidence_signals["final_route"] = route
            evidence_signals.setdefault("tools_schema_attached", False)
        if store_docs:
            answer_text, removed = redact_unauthorized_doc_ids(
                answer_text, request.user, store_docs
            )
            redacted_ids = set(removed)
            for index, citation in enumerate(citations):
                quote, removed = redact_unauthorized_doc_ids(citation.quote, request.user, store_docs)
                citations[index] = citation.model_copy(update={"quote": quote})
                redacted_ids.update(removed)
            if redacted_ids:
                evidence_signals["redacted_doc_ids_count"] = len(redacted_ids)
        response = PublicResponse(
            request_id=state["request_id"], status=state.get("status", "rejected"),
            answer_text=answer_text, citations=citations,
            missing_slots=state.get("missing_slots", []),
        )
        trace = InternalTrace(
            request_id=state["request_id"], user_id=request.user.user_id,
            tenant_id=request.user.tenant_id, config_snapshot=snapshot,
            internal_reason=state.get("internal_reason", ""), route_taken=route,
            llm_calls=state.get("llm_calls", 0), evidence_signals=evidence_signals,
            retrieved_chunks=[ChunkHit(chunk_id=chunk.chunk_id, doc_id=chunk.meta.doc_id, score=score)
                             for chunk, score in hits], acl_decisions=acl_decisions,
            tool_calls=tool_calls, steps=state.get("steps", 0),
            clarification_turns=state.get("clarification_turns", 0),
            node_trace=_trace(state, "finalize"),
            token_usage={"rerank_input_tokens": 0, "prompt_tokens": state.get("prompt_tokens", 0),
                         "completion_tokens": state.get("completion_tokens", 0),
                         "total_tokens": state.get("total_tokens", 0),
                         "reasoning_tokens": state.get("reasoning_tokens", 0)},
            latency_ms={"retrieval_ms": state.get("retrieval_ms", 0.0), "rerank_ms": 0.0,
                        "generation_ms": state.get("generation_ms", 0.0),
                        "audit_ms": state.get("audit_ms", 0.0), "total_ms": elapsed},
        )
        if persistent:
            result_state: dict[str, Any] = {
                "response_data": response.model_dump(mode="json"),
                "trace_data": trace.model_dump(mode="json"),
                "node_trace": trace.node_trace,
            }
            if not state.get("awaiting_clarification"):
                result_state["prior_chunk_ids"] = []
            return result_state
        return {"response": response, "trace": trace, "node_trace": trace.node_trace}

    graph = StateGraph(AgentState)
    if persistent:
        graph.add_node("prepare_turn", prepare_turn)
    graph.add_node("retrieve", retrieve)
    if adaptive_router:
        graph.add_node("route_request", route_request)
    graph.add_node("evidence_gate", evidence_gate)
    graph.add_node("expand_references", expand_references)
    graph.add_node("agent_step", agent_step)
    graph.add_node("tool_exec", tool_exec)
    graph.add_node("post_reject_audit", post_reject_audit)
    graph.add_node("finalize", finalize)
    if persistent:
        graph.add_edge(START, "prepare_turn")
        graph.add_edge("prepare_turn", "retrieve")
    else:
        graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "evidence_gate")
    graph.add_conditional_edges("evidence_gate", gate_route)
    if adaptive_router:
        graph.add_conditional_edges("route_request", adaptive_route_request)
    graph.add_conditional_edges("expand_references", expand_route)
    graph.add_conditional_edges("agent_step", agent_route)
    graph.add_conditional_edges("tool_exec", tool_route)
    graph.add_edge("post_reject_audit", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)


def run_v2(
    request: QueryRequest,
    store: VectorStore,
    llm: LLMClient | None,
    settings: Settings,
    checkpointer=None,
    adaptive_router: bool = False,
) -> tuple[PublicResponse, InternalTrace]:
    db_path = (settings.agent.checkpoint_db_path or "").strip() or None
    persistent = checkpointer is not None or db_path is not None
    state = AgentState(
        request=request if not persistent else None,
        request_id=uuid4().hex,
        current_question=request.question if persistent else None,
        user_data=request.user.model_dump(mode="json") if persistent else None,
        thread_id=request.thread_id if persistent else None,
        steps=0, llm_calls=0, prompt_tokens=0, completion_tokens=0, total_tokens=0,
        reasoning_tokens=0, node_trace=[], tool_calls=[], messages=[], pending_tool_calls=[],
        search_calls=0, seen_queries=[_norm_query(request.question)], calc_calls=0, seen_calcs=[],
        agent_added_chunks=0, status="rejected", answer_text=REFUSAL if llm is not None else "",
        citations=[], internal_reason="", retrieval_ms=0.0, generation_ms=0.0, audit_ms=0.0,
        started_at=perf_counter(), missing_slots=[], clarification_turns=0, asked_slots=[],
        terminal_ready=False, clarify_self_checked=False, needs_clarify_self_check=False,
        awaiting_clarification=False, pending_missing_slots=[],
        root_question=request.question, effective_question=request.question,
        collected_slots={}, user_supplements=[], turn_history=[], prior_chunk_ids=[],
        resumed_from_clarification=False,
    )
    if persistent:
        for key in ("request", "awaiting_clarification", "pending_missing_slots", "root_question",
                    "effective_question", "collected_slots", "user_supplements", "asked_slots",
                    "clarification_turns", "turn_history", "prior_chunk_ids"):
            state.pop(key, None)
    if checkpointer is not None:
        saver = checkpointer
        result = build_v2_graph(store, llm, settings, checkpointer=saver, adaptive_router=adaptive_router).invoke(
            state, config={"configurable": {"thread_id": scoped_thread_id(request.user, request.thread_id)}}
        )
    elif db_path is not None:
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        with SqliteSaver.from_conn_string(db_path) as saver:
            result = build_v2_graph(store, llm, settings, checkpointer=saver, adaptive_router=adaptive_router).invoke(
                state, config={"configurable": {"thread_id": scoped_thread_id(request.user, request.thread_id)}}
            )
    else:
        result = build_v2_graph(store, llm, settings, adaptive_router=adaptive_router).invoke(state)
    if persistent:
        return PublicResponse.model_validate(result["response_data"]), InternalTrace.model_validate(result["trace_data"])
    return result["response"], result["trace"]
