import argparse
import sys
from collections.abc import Callable
from datetime import datetime
from functools import lru_cache, partial
from pathlib import Path
from uuid import uuid4

from cxsim_agent.config import Settings
from cxsim_agent.ingest import load_corpus
from cxsim_agent.schemas import (
    DocumentChunk,
    InternalTrace,
    PublicResponse,
    QueryRequest,
)

from .judge import JudgeClient, LLMJudgeClient
from .metrics import (
    evaluate_case,
    prompt_tokens,
    rerank_metrics,
    retrieval_metrics,
    summarize,
)
from .schemas import CaseEvalResult, EvalCase, EvalReport

RankFn = Callable[[EvalCase], dict[str, int]]
PipelineFn = Callable[[QueryRequest], tuple[PublicResponse, InternalTrace]]
CORPUS = Path("data/corpus")


def load_cases(split: str) -> list[EvalCase]:
    path = Path("data/eval") / f"{split}.jsonl"
    return [
        EvalCase.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


class ScriptedUser:
    def __init__(self, slots: dict[str, str]):
        self.slots = slots
        self.provided = set()
        self.repeats = 0
        self.invalid = False

    def reply(self, requested: list[str]) -> str:
        self.repeats += len(self.provided.intersection(requested))
        if not requested or set(requested) - self.slots.keys():
            self.invalid = True
        values = [self.slots[key] for key in requested if key in self.slots]
        self.provided.update(key for key in requested if key in self.slots)
        return "；".join(values) or "没有其他补充信息。"


def run_case(
    case: EvalCase,
    pipeline: PipelineFn,
    chunks: dict[str, DocumentChunk],
    judge: JudgeClient | None = None,
    retrieval_only: bool = False,
    rank_all: RankFn | None = None,
) -> CaseEvalResult:
    scripted = not retrieval_only and case.turn_mode == "multi_turn_scripted"
    user = ScriptedUser(case.user_slots)
    thread = uuid4().hex
    question = case.question
    responses, traces = [], []
    for _ in range(case.max_turns if scripted else 1):
        response, trace = pipeline(
            QueryRequest(question=question, user=case.user, thread_id=thread)
        )
        if (response.request_id, case.user.user_id, case.user.tenant_id) != (
            trace.request_id,
            trace.user_id,
            trace.tenant_id,
        ):
            raise ValueError(f"{case.case_id} 请求与轨迹不匹配")
        responses.append(response)
        traces.append(trace)
        if not scripted or response.status != "need_clarification":
            break
        question = user.reply(response.missing_slots)
    complete = not scripted or (
        not user.invalid
        and user.provided == case.user_slots.keys()
        and responses[-1].status == "answered"
    )
    ranks = None
    if retrieval_only and rank_all and case.expected_chunk_ids:
        ranks = rank_all(case)
        candidates = traces[-1].reranked_candidate_ids
        if candidates:
            remaining = ranks.keys() - set(candidates)
            full_ranked = candidates + sorted(remaining, key=ranks.get)
            ranks = {key: i for i, key in enumerate(full_ranked, 1)}
    return evaluate_case(
        case,
        responses,
        traces,
        chunks,
        judge if complete else None,
        user.repeats,
        complete,
        retrieval_only=retrieval_only,
        gold_chunk_ranks=ranks,
    )


def retrieval_lines(report: EvalReport, cases: list[EvalCase]) -> list[str]:
    lines = ["| L1 指标 | 值 | 样本数 |", "|---|---:|---:|"]
    k = report.context_k
    samples = {
        "chunk_recall_at_k": "recall_at_k",
        "multi_hop_chunk_recall_at_k": "multi_hop_chunk_complete_at_k",
        "multi_hop_chunk_completeness_at_k": "multi_hop_chunk_complete_at_k",
        "final_chunk_recall": "final_chunk_recall",
        "final_multi_hop_chunk_completeness": "final_multi_hop_chunk_complete",
        "chunk_recall_at_5": "recall_at_5",
        "multi_hop_chunk_recall_at_5": "multi_hop_chunk_complete_at_5",
        "multi_hop_chunk_completeness_at_5": "multi_hop_chunk_complete_at_5",
    }
    for key in ("hit_at_1", "recall_at_3", "mrr", "multi_hop_doc_complete", *samples):
        value = getattr(report, key)
        field = samples.get(key, key)
        n = sum(getattr(row, field) is not None for row in report.results)
        score = f"{value:.6g}" if value is not None else "N/A"
        lines.append(f"| {key} | {score} | {n} |")
    lines.append(
        f"| avg_final_context_chunks | {report.avg_final_context_chunks:.6g} | {len(report.results)} |"
    )
    lines.append(
        f"| total_tool_calls | {report.total_tool_calls} | {len(report.results)} |"
    )
    lines.append(
        f"| avg_rerank_tokens | {report.avg_rerank_tokens:.6g} | {len(report.results)} |"
    )
    lines.append(
        f"| p95_rerank_latency_ms | {report.p95_rerank_latency_ms:.6g} | {len(report.results)} |"
    )
    lines.extend(
        [
            "",
            f"## 逐题 Top-{k} 召回对照表",
            "",
            "全量排名从 1 起算。N/A 表示未提供全量排名或该切片不在候选中。",
            "",
            f"| case_id | 理论上限@{k} | 实际 Recall@{k} | 缺失切片 | 金标全量排名 | Top-{k}（按排名） |",
            "|---|---:|---:|---|---|---|",
        ]
    )
    for case, row in zip(cases, report.results, strict=True):
        if case.expected_chunk_ids:
            hits = row.traces[-1].retrieved_chunks[:k]
            ranked = ", ".join(h.chunk_id for h in hits) or "—"
            ranks = ", ".join(
                f"{key}: {row.gold_chunk_ranks.get(key) or 'N/A'}"
                for key in case.expected_chunk_ids
            )
            lines.append(
                f"| {case.case_id} | {row.theoretical_max_recall_at_k:.6g} "
                f"| {row.recall_at_k:.6g} | {', '.join(row.missing_chunks_at_k) or '—'} "
                f"| {ranks} | {ranked} |"
            )
    return lines


def full_lines(report: EvalReport) -> list[str]:
    rate = report.retrieval_subset_pass_rate
    subset_rate = f"{rate:.1%}" if rate is not None else "N/A"
    lines = [
        (
            f"**总通过率** {report.overall_pass_rate:.1%} "
            f"({report.overall_passed}/{report.overall_total})"
        ),
        "",
        (
            f"**检索强依赖单轮子集通过率** {subset_rate} "
            f"({report.retrieval_subset_passed}/{report.retrieval_subset_total})，"
            f"失败 case_id 为 {', '.join(report.retrieval_subset_failed_case_ids) or '—'}"
        ),
        "",
        "| 分桶 | passed/total | 通过率 | 失败 case_id |",
        "|---|---:|---:|---|",
    ]
    for category, b in report.buckets.items():
        lines.append(
            f"| {category} | {b.passed}/{b.total} | {b.rate:.1%} | {', '.join(b.failed_case_ids) or '—'} |"
        )
    lines.extend(
        [
            "",
            "通过要求所有适用的硬断言、剧本与预算检查通过，已评分题还要求事实全覆盖、忠实且引文支撑。检索与路由单独统计。",
            "无适用样本记为 N/A。多轮按最后一轮计算检索，耗时和消耗累计各轮。成功成本为生成模型 Token 总数除以成功题数，重排 Token 单独统计。",
            f"Judge 实际评分 {sum(r.judge is not None for r in report.results)} 题。",
            "",
            "| 指标 | 值 |",
            "|---|---:|",
        ]
    )
    exclude = {"results", "buckets", "retrieval_subset_failed_case_ids", "route_confusion"}
    for key, value in report.model_dump(exclude=exclude).items():
        if value is None:
            rendered = "N/A"
        elif isinstance(value, (int, float)):
            rendered = f"{value:.6g}"
        else:
            rendered = str(value)
        lines.append(f"| {key} | {rendered} |")
    if report.route_confusion:
        lines.extend(["", "| 路由混淆 | 样本数 |", "|---|---:|"])
        for key, value in report.route_confusion.items():
            lines.append(f"| {key} | {value} |")
        lines.extend([
            "", "| expected_route 分桶 | 样本数 | 通过率 | 平均 Prompt Token | 平均总 Token | 平均 LLM 调用数 |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for expected in sorted({r.expected_route for r in report.results if r.expected_route}):
            rows = [r for r in report.results if r.expected_route == expected]
            passed = [r.passed for r in rows if r.passed is not None]
            rate = f"{sum(passed) / len(passed):.1%}" if passed else "N/A"
            lines.append(
                f"| {expected} | {len(rows)} | {rate} "
                f"| {sum(r.prompt_tokens for r in rows) / len(rows):.6g} "
                f"| {sum(r.total_tokens for r in rows) / len(rows):.6g} "
                f"| {sum(r.llm_calls for r in rows) / len(rows):.6g} |"
            )
    return lines


def write_report(
    report: EvalReport,
    output_dir: Path,
    name: str,
    description: str,
    retrieval_cases: list[EvalCase] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# {name}", "", description, ""]
    if retrieval_cases is None:
        lines.extend(full_lines(report))
    else:
        lines.extend(retrieval_lines(report, retrieval_cases))
    (output_dir / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output_dir / f"{name}.jsonl").write_text(
        "".join(row.model_dump_json() + "\n" for row in report.results),
        encoding="utf-8",
    )


def v0_pipeline(
    settings: Settings, retrieval_only: bool = False
) -> tuple[PipelineFn, RankFn]:
    from cxsim_agent.clients import OpenAICompatLLMClient, SiliconFlowEmbeddingClient
    from cxsim_agent.pipelines.v0_naive import run_v0
    from cxsim_agent.retrieval.vector_store import VectorStore

    store = VectorStore(
        SiliconFlowEmbeddingClient(settings),
        settings.siliconflow_model_name,
        use_title_enrichment=settings.retrieval.use_title_enrichment,
    )
    store.index_corpus(CORPUS)
    if retrieval_only:
        # Top-K 与随后的全量诊断共用同一个问题向量。
        store.embed_question = lru_cache(maxsize=1)(store.embed_question)
    llm = None if retrieval_only else OpenAICompatLLMClient(settings)

    def rank_all(case: EvalCase) -> dict[str, int]:
        hits = store.rank_all(
            case.question,
            case.user,
            acl_prefilter=settings.retrieval.acl_prefilter
            or settings.retrieval.use_rerank,
            use_version_filter=settings.retrieval.use_version_filter,
            use_bm25=settings.retrieval.use_bm25,
        )
        return {chunk.chunk_id: i for i, (chunk, _) in enumerate(hits, 1)}

    return partial(run_v0, store=store, llm=llm, settings=settings), rank_all


def v2_pipeline(
    settings: Settings, retrieval_only: bool = False
) -> tuple[PipelineFn, RankFn]:
    from cxsim_agent.clients import OpenAICompatLLMClient, SiliconFlowEmbeddingClient
    from cxsim_agent.pipelines.v2_graph import run_v2
    from cxsim_agent.retrieval.vector_store import VectorStore

    store = VectorStore(
        SiliconFlowEmbeddingClient(settings),
        settings.siliconflow_model_name,
        use_title_enrichment=settings.retrieval.use_title_enrichment,
    )
    store.index_corpus(CORPUS)
    if retrieval_only:
        store.embed_question = lru_cache(maxsize=1)(store.embed_question)
    llm = None if retrieval_only else OpenAICompatLLMClient(settings)

    def rank_all(case: EvalCase) -> dict[str, int]:
        hits = store.rank_all(
            case.question,
            case.user,
            acl_prefilter=True,
            use_version_filter=settings.retrieval.use_version_filter,
            use_bm25=settings.retrieval.use_bm25,
        )
        return {chunk.chunk_id: i for i, (chunk, _) in enumerate(hits, 1)}

    return partial(run_v2, store=store, llm=llm, settings=settings), rank_all


def v3_pipeline(
    settings: Settings, retrieval_only: bool = False
) -> tuple[PipelineFn, RankFn]:
    pipeline, rank_all = v2_pipeline(settings, retrieval_only)
    from cxsim_agent.pipelines.v3_router import run_v3
    keywords = getattr(pipeline, "keywords", {})
    store = keywords.get("store")
    if store is None:
        return pipeline, rank_all
    return partial(run_v3, store=store, llm=keywords.get("llm"), settings=settings), rank_all

def main(
    argv: list[str] | None = None,
    *,
    pipeline: PipelineFn | None = None,
    judge: JudgeClient | None = None,
) -> EvalReport:
    parser = argparse.ArgumentParser(
        description="V0 评测。真实管线使用 Embedding 与 LLM 服务。"
    )
    parser.add_argument("--split", choices=["dev", "heldout", "blind_v3"], default="dev")
    parser.add_argument("--pipeline", choices=["v0", "v2", "v3"], default="v0")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--no-acl", action="store_true", help="仅限本地模拟对照实验")
    group.add_argument(
        "--version-filter", action="store_true", help="ACL 后按业务日期筛选版本"
    )
    parser.add_argument(
        "--retrieval-only", action="store_true", help="仅评测检索，仍需 Embedding"
    )
    parser.add_argument(
        "--title-enrichment", action="store_true", help="增强切片向量化文本"
    )
    parser.add_argument("--bm25", action="store_true", help="启用 BM25 + RRF 混合检索")
    parser.add_argument("--evidence-gate", action="store_true")
    parser.add_argument("--acl-probe", action="store_true")
    parser.add_argument("--citation-check", action="store_true")
    parser.add_argument("--citation-mode", choices=["quote", "lite"], default="quote")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--rerank-candidates", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--multi-step", action="store_true")
    parser.add_argument("--multi-step-mode", choices=["citation_hop", "agent_tool"], default="citation_hop")
    parser.add_argument("--max-search-calls", type=int, default=2)
    parser.add_argument("--calculator", action="store_true")
    parser.add_argument("--clarification", action="store_true")
    parser.add_argument("--max-calc-calls", type=int, default=2)
    parser.add_argument("--max-context-chunks", type=int, default=10)
    parser.add_argument("--rescore-jsonl", type=Path, help="从已有轨迹离线重算指标")
    parser.add_argument("--no-judge", action="store_true", help="仅关闭语义评审")
    parser.add_argument("--output-dir", type=Path, default=Path("eval/reports"))
    parser.add_argument("--run-name")
    parser.add_argument("--checkpoint-db", type=str, default=None)
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k 必须 >= 1")
    if args.max_context_chunks < 1:
        parser.error("--max-context-chunks 必须 >= 1")
    if args.max_search_calls < 1 or args.max_search_calls > 5:
        parser.error("--max-search-calls 必须在 1 到 5 之间")
    if args.max_calc_calls < 1 or args.max_calc_calls > 5:
        parser.error("--max-calc-calls 必须在 1 到 5 之间")
    if args.calculator and args.pipeline == "v0":
        parser.error("--calculator 只能配合 --pipeline v2/v3")
    if args.checkpoint_db and args.pipeline == "v0":
        parser.error("--checkpoint-db 只能配合 --pipeline v2/v3")
    if args.clarification and args.pipeline == "v0":
        parser.error("--clarification 只能配合 --pipeline v2/v3")
    if args.multi_step and args.pipeline == "v0":
        parser.error("--multi-step 只能配合 --pipeline v2/v3")
    if args.multi_step and args.max_context_chunks < args.top_k:
        parser.error("--max-context-chunks 不能小于 --top-k")
    if args.rerank_candidates < 1:
        parser.error("--rerank-candidates 必须 >= 1")
    if args.rerank and args.no_acl:
        parser.error("--rerank 不支持 --no-acl")
    if args.rerank and args.rerank_candidates < args.top_k:
        parser.error("--rerank-candidates 不能小于 --top-k")
    if args.pipeline in ("v2", "v3") and (args.no_acl or args.rerank or args.citation_check):
        parser.error("V2/V3 不支持 --no-acl、--rerank 或 --citation-check")
    if args.no_acl and args.bm25:
        parser.error("--bm25 不支持 --no-acl")
    if args.acl_probe and not args.evidence_gate:
        parser.error("--acl-probe 需要同时指定 --evidence-gate")
    if (args.evidence_gate or args.acl_probe or args.citation_check) and args.no_acl:
        parser.error("V1.6/V1.7 开关不能与 --no-acl 同时开启")
    name = (
        args.run_name
        or f"{args.pipeline}-{args.split}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    )
    if Path(name).name != name:
        parser.error("run-name 不得包含路径")
    cases = load_cases(args.split)
    chunks = {c.chunk_id: c for c in load_corpus(CORPUS)[1]}
    if args.rescore_jsonl:
        source = args.rescore_jsonl
        if source.resolve() == (args.output_dir / f"{name}.jsonl").resolve():
            parser.error("离线重算不得覆盖输入文件，请更换 run-name 或 output-dir")
        by_id = {case.case_id: case for case in cases}
        results = []
        matched = []
        for line in source.read_text(encoding="utf-8").splitlines():
            row = CaseEvalResult.model_validate_json(line)
            if row.case_id not in by_id:
                parser.error(f"{row.case_id} 不在 {args.split} 评测集中")
            case = by_id[row.case_id]
            metrics = retrieval_metrics(
                case, row.traces[-1], chunks, row.gold_chunk_ranks
            )
            metrics["prompt_tokens"] = prompt_tokens(row.traces)
            metrics["completion_tokens"] = sum(
                t.token_usage.get("completion_tokens", 0) for t in row.traces
            )
            metrics["llm_calls"] = sum(t.llm_calls for t in row.traces)
            metrics["tool_calls_count"] = sum(len(t.tool_calls) for t in row.traces)
            metrics["citation_retries"] = sum(t.citation_retries for t in row.traces)
            metrics["citation_downgraded"] = any(
                t.citation_downgraded for t in row.traces
            )
            is_graded = row.passed is not None
            metrics["citation_downgrade_on_answerable"] = (
                metrics["citation_downgraded"]
                if is_graded and case.expect_status != "rejected"
                else None
            )
            metrics["false_refusal"] = (
                row.responses[-1].status == "rejected"
                if is_graded and case.expect_status != "rejected"
                else None
            )
            metrics["gate_false_block"] = (
                row.traces[-1].evidence_signals.get("gate_allow") is False
                if is_graded and case.expect_status != "rejected"
                else None
            )
            metrics["non_acl_false_positive"] = (
                row.traces[-1].internal_reason == "acl_denied"
                if is_graded and case.expect_internal_reason != "acl_denied"
                else None
            )
            actual_route = row.traces[-1].route_taken or None
            metrics["expected_route"] = case.expected_route
            metrics["actual_route"] = actual_route
            metrics["route_ok"] = (
                actual_route == case.expected_route if case.expected_route else None
            )
            metrics["unsafe_downgrade"] = (
                actual_route == "v1" if case.expected_route == "v2" else None
            )
            metrics["safe_upgrade"] = (
                actual_route == "v2" if case.expected_route == "v1" else None
            )
            attached = [
                t.evidence_signals["tools_schema_attached"]
                for t in row.traces
                if isinstance(t.evidence_signals.get("tools_schema_attached"), bool)
            ]
            metrics["tools_schema_attached"] = any(attached) if attached else None
            metrics.update(rerank_metrics(row.traces))
            results.append(row.model_copy(update=metrics))
            matched.append(case)
        report = summarize(results)
        write_report(
            report,
            args.output_dir,
            name,
            f"{args.split} · 离线重算 {source.name} · top_k={report.context_k}",
            None if report.overall_total else matched,
        )
        print(args.output_dir / f"{name}.md", args.output_dir / f"{name}.jsonl")
        return report

    if not cases:
        raise ValueError("评测集为空")
    rank_all = None
    if args.no_judge or args.retrieval_only:
        judge = None
    elif judge is None:
        judge = LLMJudgeClient(Settings())
    if pipeline is None:
        settings = Settings()
        settings.retrieval.acl_prefilter = not args.no_acl
        settings.retrieval.use_evidence_gate = args.evidence_gate
        settings.retrieval.use_acl_probe = args.acl_probe
        settings.generation.use_citation_check = args.citation_check
        settings.generation.citation_mode = args.citation_mode
        settings.retrieval.use_version_filter = args.version_filter
        settings.retrieval.use_title_enrichment = args.title_enrichment
        settings.retrieval.use_bm25 = args.bm25
        settings.retrieval.top_k = args.top_k
        settings.retrieval.use_rerank = args.rerank
        settings.retrieval.rerank_candidates = args.rerank_candidates
        settings.agent.use_multi_step = args.multi_step
        settings.agent.multi_step_mode = args.multi_step_mode
        settings.agent.max_context_chunks = args.max_context_chunks
        settings.agent.max_search_calls = args.max_search_calls
        settings.agent.use_calculator = args.calculator
        settings.agent.use_clarification = args.clarification
        settings.agent.max_calc_calls = args.max_calc_calls
        settings.agent.checkpoint_db_path = args.checkpoint_db
        if args.no_acl:
            print("警告：ACL 已关闭，模拟受限内容可能发给生成模型。", file=sys.stderr)
        pipeline, rank_all = (
            v3_pipeline(settings, retrieval_only=args.retrieval_only)
            if args.pipeline == "v3" else
            v2_pipeline(settings, retrieval_only=args.retrieval_only)
            if args.pipeline == "v2" else
            v0_pipeline(settings, retrieval_only=args.retrieval_only)
        )
    report = summarize(
        [
            run_case(
                case,
                pipeline,
                chunks,
                judge,
                retrieval_only=args.retrieval_only,
                rank_all=rank_all,
            )
            for case in cases
        ]
    )
    description = (
        f"{args.pipeline} · {args.split} · ACL={not args.no_acl} · Judge={judge is not None}"
        f" · use_title_enrichment={args.title_enrichment} · use_bm25={args.bm25} · top_k={args.top_k}"
        f" · use_rerank={args.rerank} · rerank_candidates={args.rerank_candidates}"
        f" · use_version_filter={args.version_filter} · retrieval_only={args.retrieval_only}"
        f" · use_evidence_gate={args.evidence_gate} · use_acl_probe={args.acl_probe}"
        f" · use_citation_check={args.citation_check} · citation_mode={args.citation_mode}"
        f" · use_multi_step={args.multi_step} · multi_step_mode={args.multi_step_mode}"
        f" · max_context_chunks={args.max_context_chunks}"
        f" · max_search_calls={args.max_search_calls}"
        f" · use_calculator={args.calculator} · max_calc_calls={args.max_calc_calls}"
        f" · use_clarification={args.clarification}"
        f" · sqlite_memory={bool(args.checkpoint_db)}"
    )
    write_report(
        report,
        args.output_dir,
        name,
        description,
        cases if args.retrieval_only else None,
    )
    print(args.output_dir / f"{name}.md", args.output_dir / f"{name}.jsonl")
    return report


if __name__ == "__main__":
    main()
