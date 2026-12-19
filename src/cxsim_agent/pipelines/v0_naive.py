import re
from time import perf_counter
from uuid import uuid4

from ..clients import LLMClient, LLMResult
from ..config import Settings
from ..retrieval.vector_store import VectorStore
from ..schemas import ChunkHit, Citation, InternalTrace, PublicResponse, QueryRequest

REFUSAL = "当前可访问的资料不足以回答该问题。"


def run_v0(
    request: QueryRequest, store: VectorStore, llm: LLMClient | None, settings: Settings
) -> tuple[PublicResponse, InternalTrace]:
    """Pass llm=None for a retrieval-only trace with an empty placeholder response."""
    start = perf_counter()
    request_id = uuid4().hex
    use_version_filter = settings.retrieval.use_version_filter
    use_bm25 = settings.retrieval.use_bm25
    acl_prefilter = settings.retrieval.acl_prefilter or use_version_filter or use_bm25
    top_k = settings.retrieval.top_k
    hits, decisions = store.search(
        request.question,
        request.user,
        top_k=top_k,
        acl_prefilter=acl_prefilter,
        use_version_filter=use_version_filter,
        use_bm25=use_bm25,
    )
    retrieved = perf_counter()
    result = LLMResult(REFUSAL, 0, 0, 0)
    citations = []
    if hits and llm is not None:
        context = "\n\n".join(
            f"[{i}] {c.meta.title} · {c.section}\n{c.text}"
            for i, (c, _) in enumerate(hits, 1)
        )
        result = llm.generate(
            "你是鑫存半导体知识助手。仅依据下列资料简短回答问题，在依据后标注 [1] 这样的资料编号。"
            f"资料不足时只回答“{REFUSAL}”，不要猜测或透露其他资料的存在。\n"
            f"资料：\n{context}\n问题：{request.question}"
        )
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
    end = perf_counter()
    rejected = result.text == REFUSAL
    response = PublicResponse(
        request_id=request_id,
        status="rejected" if rejected else "answered",
        answer_text=result.text if llm is not None else "",
        citations=citations,
    )
    snapshot = settings.safe_snapshot()
    snapshot["retrieval"].update(
        use_rerank=False,
        top_k=top_k,
        acl_prefilter=acl_prefilter,
        score_type="rrf" if use_bm25 else "cosine",
    )
    snapshot["generation"]["use_citation_check"] = False
    snapshot["agent"].update(
        use_multi_step=False, use_clarification=False, use_calculator=False
    )
    route = "v0_naive"
    if use_bm25:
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
        internal_reason="no_evidence" if rejected and llm is not None else "",
        retrieved_chunks=[
            ChunkHit(chunk_id=c.chunk_id, doc_id=c.meta.doc_id, score=score)
            for c, score in hits
        ],
        acl_decisions=decisions,
        token_usage={
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.total_tokens,
        },
        latency_ms={
            "retrieval_ms": (retrieved - start) * 1000,
            "generation_ms": (end - retrieved) * 1000
            if hits and llm is not None
            else 0,
            "total_ms": (end - start) * 1000,
        },
    )
    return response, trace
