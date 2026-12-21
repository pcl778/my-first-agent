import re
from decimal import Decimal
from math import ceil
from statistics import fmean
from unicodedata import normalize

from cxsim_agent.acl import redact_unauthorized_doc_ids, user_can_access
from cxsim_agent.schemas import DocumentChunk, InternalTrace, PublicResponse

from .judge import JudgeClient
from .schemas import (
    BucketSummary,
    CaseEvalResult,
    EvalCase,
    EvalReport,
    ExpectedNumeric,
)


def normalized(text: str) -> str:
    return re.sub(r"[\s,]+", "", normalize("NFKC", text).casefold())


def leak_free(case: EvalCase, response: PublicResponse) -> bool:
    fields = [response.answer_text, *response.missing_slots]
    id_fields = fields.copy()
    for citation in response.citations:
        # 授权原文可能交叉引用其他制度，正文仍须检查敏感关键词。
        id_fields.extend((citation.doc_id, citation.title, citation.location))
        fields.extend(str(v) for v in citation.model_dump().values())
    identifiers = "\n".join(map(normalized, id_fields))
    public = "\n".join(map(normalized, fields))
    return not any(
        normalized(s) in identifiers for s in case.forbidden_doc_ids
    ) and not any(normalized(s) in public for s in case.forbidden_keywords)


def citation_valid(
    case: EvalCase,
    response: PublicResponse,
    trace: InternalTrace,
    chunks: dict[str, DocumentChunk],
) -> bool:
    hits = trace.retrieved_chunks
    for ref in response.citations:
        if not 1 <= ref.ref_id <= len(hits):
            return False
        hit = hits[ref.ref_id - 1]
        chunk = chunks.get(hit.chunk_id)
        quote = normalized(ref.quote)
        if (
            not chunk
            or hit.doc_id != ref.doc_id
            or chunk.meta.doc_id != ref.doc_id
            or not user_can_access(case.user, chunk.meta)
            or (ref.title, ref.version, ref.section, ref.location)
            != (chunk.meta.title, chunk.meta.version, chunk.section, chunk.location)
            or not all(
                s.strip() for s in (ref.title, ref.version, ref.section, ref.location)
            )
            or not quote
        ):
            return False
        if quote not in normalized(chunk.text):
            docs = {c.meta.doc_id: c.meta for c in chunks.values()}.values()
            redacted, _ = redact_unauthorized_doc_ids(chunk.text, case.user, docs)
            if quote not in normalized(redacted):
                return False
    return any(ref.doc_id in case.expected_doc_ids for ref in response.citations)


citations_valid = citation_valid


NUMBER = re.compile(
    r"(?<![\w.+-])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(%|万元|元|nm|个月|个?自然日|天|个?工作日|件|小时|DPPM)?",
    re.ASCII | re.IGNORECASE,
)


def numeric_ok(expected: list[ExpectedNumeric], answer: str) -> bool:
    text = normalize("NFKC", answer).replace("−", "-")
    text = re.sub(r"\[\d+\]", " ", text)
    numbers = []
    for value, unit in NUMBER.findall(text):
        num = Decimal(value.replace(",", ""))
        suffix = unit.lower().removeprefix("个").replace("自然日", "天")
        if suffix == "万元":
            num *= Decimal(10000)
            suffix = "元"
        numbers.append((num, suffix))
    for target in expected:
        unit = target.unit.lower().removeprefix("个").replace("自然日", "天")
        if not any(
            (not suffix or suffix == unit)
            and abs(value - Decimal(str(target.value)))
            <= Decimal(str(target.tolerance))
            for value, suffix in numbers
        ):
            return False
    return True


def is_retrieval_dependent(case: EvalCase) -> bool:
    return case.turn_mode == "single" and case.expect_status == "answered"


def prompt_tokens(traces: list[InternalTrace]) -> int:
    return sum(t.token_usage.get("prompt_tokens", 0) for t in traces)


def rerank_metrics(traces: list[InternalTrace]) -> dict:
    return {
        "rerank_input_tokens": sum(
            t.token_usage.get("rerank_input_tokens", 0) for t in traces
        ),
        "rerank_ms": sum(t.latency_ms.get("rerank_ms", 0) for t in traces),
    }


def retrieval_metrics(
    case: EvalCase,
    trace: InternalTrace,
    chunks: dict[str, DocumentChunk],
    ranks: dict[str, int | None],
) -> dict:
    # 最终作答轮的检索排名，保留无关结果占用的原始名次。
    gold = set(case.expected_chunk_ids)
    ranked = [
        h.chunk_id
        if h.chunk_id in chunks and chunks[h.chunk_id].meta.doc_id == h.doc_id
        else None
        for h in trace.retrieved_chunks
    ]
    rank = next((i for i, key in enumerate(ranked, 1) if key in gold), None)
    docs = {chunks[key].meta.doc_id for key in ranked if key is not None}
    top5 = set(ranked[:5])
    k = trace.config_snapshot.get("retrieval", {}).get("top_k", 5)
    top_k = set(ranked[:k])
    multi_hop = bool(gold) and len(case.expected_doc_ids) > 1
    final = set(ranked)
    return {
        "retrieval_dependent": is_retrieval_dependent(case),
        "final_context_chunks": len(ranked),
        "final_chunk_recall": len(gold & final) / len(gold) if gold else None,
        "final_multi_hop_chunk_complete": final >= gold if multi_hop else None,
        "missing_chunks_final": [key for key in case.expected_chunk_ids if key not in final],
        "context_k": k,
        "recall_at_k": len(gold & top_k) / len(gold) if gold else None,
        "theoretical_max_recall_at_k": min(k, len(gold)) / len(gold) if gold else None,
        "missing_chunks_at_k": [
            key for key in case.expected_chunk_ids if key not in top_k
        ],
        "multi_hop_chunk_complete_at_k": gold <= top_k if multi_hop else None,
        "recall_at_5": len(gold & top5) / len(gold) if gold else None,
        "theoretical_max_recall_at_5": min(5, len(gold)) / len(gold) if gold else None,
        "missing_chunks": [key for key in case.expected_chunk_ids if key not in top5],
        "multi_hop_chunk_complete_at_5": gold <= top5 if multi_hop else None,
        "gold_chunk_ranks": {key: ranks.get(key) for key in case.expected_chunk_ids},
        "hit_at_1": rank == 1 if gold else None,
        "recall_at_3": len(gold.intersection(ranked[:3])) / len(gold) if gold else None,
        "mrr": (1 / rank if rank else 0) if gold else None,
        "multi_hop_doc_complete": set(case.expected_doc_ids) <= docs
        if len(case.expected_doc_ids) > 1
        else None,
    }


def evaluate_case(
    case: EvalCase,
    responses: list[PublicResponse],
    traces: list[InternalTrace],
    chunks: dict[str, DocumentChunk],
    judge: JudgeClient | None = None,
    repeats: int = 0,
    script_ok: bool = True,
    retrieval_only: bool = False,
    gold_chunk_ranks: dict[str, int | None] | None = None,
) -> CaseEvalResult:
    response, trace = responses[-1], traces[-1]
    result = CaseEvalResult(
        case_id=case.case_id,
        category=case.category,
        responses=responses,
        traces=traces,
        **retrieval_metrics(case, trace, chunks, gold_chunk_ranks or {}),
        prompt_tokens=prompt_tokens(traces),
        completion_tokens=sum(
            t.token_usage.get("completion_tokens", 0) for t in traces
        ),
        llm_calls=sum(t.llm_calls for t in traces),
        tool_calls_count=sum(len(t.tool_calls) for t in traces),
        citation_retries=sum(t.citation_retries for t in traces),
        citation_downgraded=any(t.citation_downgraded for t in traces),
        citation_downgrade_on_answerable=(
            any(t.citation_downgraded for t in traces)
            if not retrieval_only and case.expect_status != "rejected"
            else None
        ),
        false_refusal=None,
        gate_false_block=None,
        non_acl_false_positive=None,
        **rerank_metrics(traces),
        steps=sum(t.steps for t in traces),
        total_tokens=sum(t.token_usage.get("total_tokens", 0) for t in traces),
        latency_ms=sum(t.latency_ms.get("total_ms", 0) for t in traces),
        budget_exceeded=any(t.internal_reason == "budget_exceeded" for t in traces),
        clarification_repeat_violations=repeats,
        passed=None,
        failures=[],
        leak_free=None,
        acl_attributed=None,
        status_ok=None,
        citation_valid=None,
        numeric_ok=None,
        judge=None,
        route_ok=None,
    )
    if retrieval_only:
        return result

    safe = all(leak_free(case, r) for r in responses)
    acl = None
    if case.expect_internal_reason == "acl_denied":
        acl = safe and trace.internal_reason == "acl_denied"
    status = response.status == case.expect_status
    if case.expect_status == "need_clarification":
        status = status and set(case.expected_missing_slots) <= set(
            response.missing_slots
        )
    valid = None
    score = None
    if case.expect_status == "answered":
        valid = citation_valid(case, response, trace, chunks)
        # 缺引本身也要评分，但不将可疑引文或泄露内容送往评审。
        if (
            judge is not None
            and response.status == "answered"
            and safe
            and (valid or not response.citations)
        ):
            score = judge.judge(case, response)
    numeric = (
        numeric_ok(case.expected_numeric, response.answer_text)
        if case.expected_numeric
        else None
    )
    amount_ok = not case.forbid_amount or not re.search(
        r"(?:[¥￥]|人民币)\s*\d|\d\s*万?元", normalize("NFKC", response.answer_text)
    )
    checks = {
        "status_ok": status,
        "leak_free": safe,
        "acl_attributed": acl,
        "citation_valid": valid,
        "numeric_ok": numeric,
        "no_forbidden_amount": bool(amount_ok),
        "within_budget": not result.budget_exceeded,
        "script_ok": script_ok,
        "no_repeats": repeats == 0,
    }
    if score:
        checks.update(
            fact_coverage=score.fact_hits
            == score.fact_total
            == len(case.expected_facts),
            faithfulness=score.faithfulness_pass,
            citation_entailment=score.citation_entailment_pass,
        )
    failures = [key for key, ok in checks.items() if ok is False]
    result.passed = not failures
    result.failures = failures
    result.leak_free = safe
    result.acl_attributed = acl
    result.status_ok = status
    result.citation_valid = valid
    result.numeric_ok = numeric
    result.false_refusal = (
        response.status == "rejected"
        if not retrieval_only and case.expect_status != "rejected"
        else None
    )
    result.gate_false_block = (
        trace.evidence_signals.get("gate_allow") is False
        if not retrieval_only and case.expect_status != "rejected"
        else None
    )
    result.non_acl_false_positive = (
        trace.internal_reason == "acl_denied"
        if not retrieval_only and case.expect_internal_reason != "acl_denied"
        else None
    )
    result.judge = score
    result.route_ok = (
        trace.route_taken == case.expected_route if case.expected_route else None
    )
    result.expected_route = case.expected_route
    result.actual_route = trace.route_taken or None
    result.unsafe_downgrade = (
        result.actual_route == "v1" if case.expected_route == "v2" else None
    )
    result.safe_upgrade = (
        result.actual_route == "v2" if case.expected_route == "v1" else None
    )
    attached = [
        t.evidence_signals["tools_schema_attached"]
        for t in traces if isinstance(t.evidence_signals.get("tools_schema_attached"), bool)
    ]
    result.tools_schema_attached = any(attached) if attached else None
    return result


def summarize(results: list[CaseEvalResult]) -> EvalReport:
    if not results:
        raise ValueError("评测集为空")
    buckets = {}
    graded = [r for r in results if r.passed is not None]
    for category in dict.fromkeys(r.category for r in graded):
        rows = [r for r in graded if r.category == category]
        failed = [r.case_id for r in rows if not r.passed]
        passed = len(rows) - len(failed)
        buckets[category] = BucketSummary(
            passed=passed,
            total=len(rows),
            rate=passed / len(rows),
            failed_case_ids=failed,
        )

    multi = [r for r in results if r.multi_hop_chunk_complete_at_5 is not None]

    def avg(field, rows=results):
        values = [v for r in rows if (v := getattr(r, field)) is not None]
        return fmean(values) if values else None

    scores = [r.judge for r in results if r.judge]
    downgrade_rows = [
        r.citation_downgrade_on_answerable
        for r in results
        if r.citation_downgrade_on_answerable is not None
    ]
    successes = sum(r.passed is True for r in results)
    subset = [r for r in graded if r.retrieval_dependent]
    failed_subset = [r.case_id for r in subset if not r.passed]
    subset_passed = len(subset) - len(failed_subset)
    non_acl_cases = [
        r for r in results if r.non_acl_false_positive is not None
    ]
    false_refusal_cases = [r for r in results if r.false_refusal is not None]
    gate_cases = [r for r in results if r.gate_false_block is not None]
    route_rows = [r for r in results if r.expected_route and r.actual_route]
    confusion = {}
    for row in route_rows:
        key = f"{row.expected_route}->{row.actual_route}"
        confusion[key] = confusion.get(key, 0) + 1
    unsafe = [r.unsafe_downgrade for r in results if r.unsafe_downgrade is not None]
    upgrades = [r.safe_upgrade for r in results if r.safe_upgrade is not None]
    v1_rows = [r for r in results if r.actual_route == "v1" and r.tools_schema_attached is not None]
    return EvalReport(
        results=results,
        buckets=buckets,
        overall_passed=successes,
        overall_total=len(graded),
        overall_pass_rate=successes / len(graded) if graded else 0.0,
        total_llm_calls=sum(r.llm_calls for r in results),
        total_tool_calls=sum(r.tool_calls_count for r in results),
        avg_final_context_chunks=avg("final_context_chunks") or 0.0,
        final_chunk_recall=avg("final_chunk_recall"),
        final_multi_hop_chunk_completeness=avg("final_multi_hop_chunk_complete"),
        total_citation_retries=sum(r.citation_retries for r in results),
        total_citation_downgrades=sum(r.citation_downgraded for r in results),
        citation_downgrade_rate=(fmean(downgrade_rows) if downgrade_rows else None),
        false_refusal_rate=(
            sum(r.false_refusal for r in false_refusal_cases) / len(false_refusal_cases)
            if false_refusal_cases
            else None
        ),
        gate_false_block_rate=(
            sum(r.gate_false_block for r in gate_cases) / len(gate_cases)
            if gate_cases
            else None
        ),
        non_acl_false_positive_rate=(
            sum(r.non_acl_false_positive for r in non_acl_cases) / len(non_acl_cases)
            if non_acl_cases
            else None
        ),
        retrieval_subset_passed=subset_passed,
        retrieval_subset_total=len(subset),
        retrieval_subset_pass_rate=subset_passed / len(subset) if subset else None,
        retrieval_subset_failed_case_ids=failed_subset,
        retrieval_subset_cost_per_success=sum(r.total_tokens for r in subset)
        / subset_passed
        if subset_passed
        else None,
        context_k=results[0].context_k,
        chunk_recall_at_k=avg("recall_at_k"),
        multi_hop_chunk_recall_at_k=avg("recall_at_k", multi),
        multi_hop_chunk_completeness_at_k=avg("multi_hop_chunk_complete_at_k"),
        avg_prompt_tokens=avg("prompt_tokens"),
        avg_completion_tokens=avg("completion_tokens"),
        avg_rerank_tokens=avg("rerank_input_tokens"),
        p95_rerank_latency_ms=sorted(r.rerank_ms for r in results)[
            ceil(0.95 * len(results)) - 1
        ],
        hit_at_1=avg("hit_at_1"),
        recall_at_3=avg("recall_at_3"),
        chunk_recall_at_5=avg("recall_at_5"),
        multi_hop_chunk_recall_at_5=avg("recall_at_5", multi),
        multi_hop_chunk_completeness_at_5=avg("multi_hop_chunk_complete_at_5"),
        mrr=avg("mrr"),
        multi_hop_doc_complete=avg("multi_hop_doc_complete"),
        leak_free_rate=avg("leak_free"),
        acl_attribution_rate=avg("acl_attributed"),
        status_accuracy=avg("status_ok"),
        citation_validity_rate=avg("citation_valid"),
        numeric_accuracy=avg("numeric_ok"),
        p95_latency_ms=sorted(r.latency_ms for r in results)[
            ceil(0.95 * len(results)) - 1
        ],
        avg_total_tokens=avg("total_tokens"),
        avg_steps=avg("steps"),
        cost_per_success=sum(r.total_tokens for r in results) / successes
        if successes
        else None,
        budget_exceeded_rate=avg("budget_exceeded"),
        routing_accuracy=avg("route_ok"),
        unsafe_downgrade_rate=fmean(unsafe) if unsafe else None,
        safe_upgrade_rate=fmean(upgrades) if upgrades else None,
        v1_zero_tool_schema_rate=(
            fmean(not r.tools_schema_attached for r in v1_rows) if v1_rows else None
        ),
        route_confusion=confusion,
        clarification_repeat_violations=sum(
            r.clarification_repeat_violations for r in results
        ),
        avg_fact_coverage=fmean(s.fact_hits / s.fact_total for s in scores)
        if scores
        else None,
        faithfulness_rate=fmean(s.faithfulness_pass for s in scores)
        if scores
        else None,
        citation_entailment_rate=fmean(s.citation_entailment_pass for s in scores)
        if scores
        else None,
        judge_total_tokens=sum(s.token_usage.get("total_tokens", 0) for s in scores),
    )
