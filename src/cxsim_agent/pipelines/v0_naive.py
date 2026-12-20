import re
from time import perf_counter
from uuid import uuid4

import httpx

from ..acl import user_can_access
from ..clients import LLMClient, LLMResult, RerankerClient, SiliconFlowRerankerClient
from ..config import Settings
from ..generation.citations import (
    build_lite_structured_prompt,
    build_structured_prompt,
    parse_lite_structured_payload,
    parse_structured_payload,
    validate_and_render,
    validate_and_render_lite,
)
from ..retrieval.vector_store import VectorStore
from ..schemas import (
    ChunkHit,
    Citation,
    DocumentChunk,
    InternalTrace,
    PublicResponse,
    QueryRequest,
)

REFUSAL = "当前可访问的资料不足以回答该问题。"


def _context_text(chunk: DocumentChunk) -> str:
    return f"{chunk.meta.title} · {chunk.section}\n{chunk.text}"


def run_v0(
    request: QueryRequest,
    store: VectorStore,
    llm: LLMClient | None,
    settings: Settings,
    reranker: RerankerClient | None = None,
) -> tuple[PublicResponse, InternalTrace]:
    """Pass llm=None for a retrieval-only trace with an empty placeholder response."""
    start = perf_counter()
    request_id = uuid4().hex
    use_version_filter = settings.retrieval.use_version_filter
    use_bm25 = settings.retrieval.use_bm25
    use_rerank = settings.retrieval.use_rerank
    use_evidence_gate = settings.retrieval.use_evidence_gate
    use_acl_probe = settings.retrieval.use_acl_probe
    use_citation_check = settings.generation.use_citation_check
    citation_mode = settings.generation.citation_mode
    citation_route = (
        "v1_7_lite_citation_check"
        if citation_mode == "lite"
        else "v1_7_citation_check"
    )
    acl_prefilter = (
        settings.retrieval.acl_prefilter
        or use_version_filter
        or use_bm25
        or use_rerank
        or use_evidence_gate
        or use_citation_check
    )
    top_k = settings.retrieval.top_k
    q_vec = None
    evidence_signals: dict[str, float | bool | None] = {}
    if use_evidence_gate:
        hits, decisions, signals, q_vec = store.search_with_signals(
            request.question,
            request.user,
            top_k=max(settings.retrieval.rerank_candidates, top_k)
            if use_rerank
            else top_k,
            acl_prefilter=True,
            use_version_filter=use_version_filter,
            use_bm25=use_bm25,
        )
        evidence_signals = {
            "auth_max_cosine": signals.auth_max_cosine,
            "auth_max_coverage": signals.auth_max_coverage,
        }
    else:
        hits, decisions = store.search(
            request.question,
            request.user,
            top_k=max(settings.retrieval.rerank_candidates, top_k)
            if use_rerank
            else top_k,
            acl_prefilter=acl_prefilter,
            use_version_filter=use_version_filter,
            use_bm25=use_bm25,
        )
    retrieved = perf_counter()
    rerank_tokens = 0
    gate_allow = True
    if use_evidence_gate:
        gate_allow = bool(hits) and (
            evidence_signals["auth_max_cosine"] >= settings.retrieval.gate_min_cosine
            or evidence_signals["auth_max_coverage"]
            >= settings.retrieval.gate_min_coverage
        )
        evidence_signals["gate_allow"] = gate_allow
    probe_hit = False
    internal_reason = ""
    if use_evidence_gate and not gate_allow and llm is not None:
        internal_reason = "no_evidence"
        if use_acl_probe:
            denied = store.probe_denied(
                request.question,
                q_vec,
                request.user,
                use_version_filter=use_version_filter,
            )
            denied_cosine = denied["denied_max_cosine"]
            denied_coverage = denied["denied_max_coverage"]
            cos_margin = denied_cosine - evidence_signals["auth_max_cosine"]
            probe_hit = (
                denied_cosine >= settings.retrieval.probe_min_cosine
                and denied_coverage >= settings.retrieval.probe_min_coverage
                and cos_margin >= settings.retrieval.probe_min_margin
            )
            evidence_signals.update(
                denied_max_cosine=denied_cosine,
                denied_max_coverage=denied_coverage,
                cos_margin=cos_margin,
                acl_probe_hit=probe_hit,
            )
            if probe_hit:
                internal_reason = "acl_denied"
        end = perf_counter()
        status = (
            "blocked"
            if internal_reason == "acl_denied"
            and not settings.generation.mask_acl_denial
            else "rejected"
        )
        response = PublicResponse(
            request_id=request_id, status=status, answer_text=REFUSAL, citations=[]
        )
        snapshot = settings.safe_snapshot()
        snapshot["retrieval"].update(
            top_k=top_k, acl_prefilter=True, score_type="rrf" if use_bm25 else "cosine"
        )
        snapshot["generation"]["use_citation_check"] = use_citation_check
        snapshot["generation"]["citation_mode"] = citation_mode
        snapshot["generation"]["citation_max_retries"] = settings.generation.citation_max_retries
        snapshot["agent"].update(
            use_multi_step=False, use_clarification=False, use_calculator=False
        )
        route = (
            citation_route
            if use_citation_check
            else ("v1_6_b_acl_probe" if use_acl_probe else "v1_6_a_evidence_gate")
        )
        trace = InternalTrace(
            request_id=request_id,
            user_id=request.user.user_id,
            tenant_id=request.user.tenant_id,
            route_taken=route,
            steps=1,
            config_snapshot=snapshot,
            internal_reason=internal_reason,
            llm_calls=0,
            evidence_signals=evidence_signals,
            retrieved_chunks=[
                ChunkHit(chunk_id=c.chunk_id, doc_id=c.meta.doc_id, score=score)
                for c, score in hits
            ],
            acl_decisions=decisions,
            token_usage={
                "rerank_input_tokens": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
            latency_ms={
                "retrieval_ms": (retrieved - start) * 1000,
                "rerank_ms": 0,
                "generation_ms": 0,
                "total_ms": (end - start) * 1000,
            },
        )
        return response, trace
    fallback = False
    candidate_ids = []
    if use_rerank:
        # 在外发边界复核权限，即使索引与当前 ACL 不一致也不发送受限正文。
        hits = [
            (c, score) for c, score in hits if user_can_access(request.user, c.meta)
        ]
        if hits:
            documents = [_context_text(c) for c, _ in hits]
            top_n = len(hits) if llm is None else min(top_k, len(hits))
            try:
                if reranker is None:
                    reranker = SiliconFlowRerankerClient(settings)
                ranked = reranker.rerank(request.question, documents, top_n=top_n)
                if (
                    len(ranked.indices) != top_n
                    or len(set(ranked.indices)) != top_n
                    or any(not 0 <= i < len(hits) for i in ranked.indices)
                ):
                    raise ValueError("Rerank 返回的序号不完整或非法")
                hits = [
                    (hits[i][0], score)
                    for i, score in zip(ranked.indices, ranked.scores, strict=True)
                ]
                rerank_tokens = ranked.input_tokens
            except (httpx.HTTPError, ValueError, RuntimeError):
                fallback = True
        if llm is None:
            candidate_ids = [c.chunk_id for c, _ in hits]
        hits = hits[:top_k]
    ranked_at = perf_counter() if use_rerank and hits else retrieved
    result = LLMResult(REFUSAL, 0, 0, 0)
    citations = []
    citation_retries = 0
    citation_downgraded = False
    citation_errors: list[str] = []
    generation_ms = 0.0
    prompt_tokens_total = 0
    completion_tokens_total = 0
    total_tokens_total = 0
    if hits and llm is not None and use_citation_check:
        retry_errors = None
        attempts = 1 + settings.generation.citation_max_retries
        is_lite = citation_mode == "lite"
        for attempt in range(attempts):
            prompt = (
                build_lite_structured_prompt(request.question, hits, retry_errors)
                if is_lite
                else build_structured_prompt(request.question, hits, retry_errors)
            )
            result = llm.generate(prompt)
            prompt_tokens_total += result.prompt_tokens
            completion_tokens_total += result.completion_tokens
            total_tokens_total += result.total_tokens
            if is_lite:
                payload, errors = parse_lite_structured_payload(result.text)
                if payload is not None:
                    valid, errors, answer_text, citations = validate_and_render_lite(
                        payload, hits, request.user
                    )
                else:
                    valid = False
            else:
                payload, errors = parse_structured_payload(result.text)
                if payload is not None:
                    valid, errors, answer_text, citations = validate_and_render(
                        payload, hits, request.user
                    )
                else:
                    valid = False
            if payload is not None and valid:
                response = PublicResponse(
                    request_id=request_id,
                    status=payload.status,
                    answer_text=answer_text,
                    citations=citations,
                )
                internal_reason = "no_evidence" if payload.status == "rejected" else ""
                break
            if attempt + 1 < attempts:
                citation_retries += 1
                retry_errors = errors
            else:
                citation_errors = errors
                citation_downgraded = True
                response = PublicResponse(
                    request_id=request_id,
                    status="rejected",
                    answer_text=REFUSAL,
                    citations=[],
                )
                internal_reason = "citation_check_failed"
    else:
        if hits and llm is not None:
            context = "\n\n".join(
                f"[{i}] {_context_text(c)}" for i, (c, _) in enumerate(hits, 1)
            )
            result = llm.generate(
                "你是鑫存半导体知识助手。仅依据下列资料简短回答问题，在依据后标注 [1] 这样的资料编号。"
                f"资料不足时只回答“{REFUSAL}”，不要猜测或透露其他资料的存在。\n"
                f"资料：\n{context}\n问题：{request.question}"
            )
            prompt_tokens_total = result.prompt_tokens
            completion_tokens_total = result.completion_tokens
            total_tokens_total = result.total_tokens
            refs = set(re.findall(r"\[(\d+)\]", result.text))
            for i, (chunk, _) in enumerate(hits, 1):
                if str(i) in refs:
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
            generation_ms = 0.0
        rejected = result.text == REFUSAL
        response = PublicResponse(
            request_id=request_id,
            status="rejected" if rejected else "answered",
            answer_text=result.text if llm is not None else "",
            citations=citations,
        )
    end = perf_counter()
    if hits and llm is not None:
        generation_ms = (end - ranked_at) * 1000
    llm_calls = (1 + citation_retries) if hits and llm is not None else 0

    snapshot = settings.safe_snapshot()
    snapshot["retrieval"].update(
        top_k=top_k,
        acl_prefilter=acl_prefilter,
        score_type="rrf" if use_bm25 else "cosine",
    )
    snapshot["generation"]["use_citation_check"] = use_citation_check
    snapshot["generation"]["citation_mode"] = citation_mode
    snapshot["generation"]["citation_max_retries"] = settings.generation.citation_max_retries
    snapshot["agent"].update(
        use_multi_step=False, use_clarification=False, use_calculator=False
    )
    route = "v0_naive"
    if use_citation_check:
        route = citation_route
    elif use_evidence_gate:
        route = "v1_6_b_acl_probe" if use_acl_probe else "v1_6_a_evidence_gate"
    elif use_rerank:
        route = "v1_5_rerank"
        snapshot["retrieval"].update(
            rerank_model=settings.siliconflow_rerank_model,
            rerank_fallback=fallback,
            score_type="rrf_fallback" if fallback else "rerank",
        )
    elif use_bm25:
        route = "v1_3_hybrid" if top_k == 5 else "v1_4_top_k"
    elif use_version_filter:
        route = (
            "v1_2_title_enrichment"
            if settings.retrieval.use_title_enrichment
            else "v1_1_version_filter"
        )
    trace = InternalTrace(
        request_id=request_id,
        user_id=request.user.user_id,
        tenant_id=request.user.tenant_id,
        route_taken=route,
        steps=1,
        config_snapshot=snapshot,
        internal_reason=internal_reason or (
            "no_evidence"
            if response.status == "rejected" and llm is not None
            else ""
        ),
        llm_calls=llm_calls,
        evidence_signals=evidence_signals,
        retrieved_chunks=[
            ChunkHit(chunk_id=c.chunk_id, doc_id=c.meta.doc_id, score=score)
            for c, score in hits
        ],
        reranked_candidate_ids=candidate_ids,
        acl_decisions=decisions,
        token_usage={
            "rerank_input_tokens": rerank_tokens,
            "prompt_tokens": prompt_tokens_total,
            "completion_tokens": completion_tokens_total,
            "total_tokens": total_tokens_total,
        },
        latency_ms={
            "retrieval_ms": (retrieved - start) * 1000,
            "rerank_ms": (ranked_at - retrieved) * 1000,
            "generation_ms": generation_ms,
            "total_ms": (end - start) * 1000,
        },
        citation_retries=citation_retries,
        citation_downgraded=citation_downgraded,
        citation_errors=citation_errors,
    )
    return response, trace
