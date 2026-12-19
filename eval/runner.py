import argparse
import sys
from collections.abc import Callable
from datetime import datetime
from functools import partial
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
from .metrics import evaluate_case, summarize
from .schemas import CaseEvalResult, EvalCase, EvalReport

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
    return evaluate_case(
        case,
        responses,
        traces,
        chunks,
        judge if complete else None,
        user.repeats,
        complete,
        retrieval_only=retrieval_only,
    )


def retrieval_lines(report: EvalReport, cases: list[EvalCase]) -> list[str]:
    lines = ["| L1 指标 | 值 | 样本数 |", "|---|---:|---:|"]
    for key in ("hit_at_1", "recall_at_3", "mrr", "multi_hop_doc_complete"):
        value = getattr(report, key)
        n = sum(getattr(row, key) is not None for row in report.results)
        score = f"{value:.6g}" if value is not None else "N/A"
        lines.append(f"| {key} | {score} | {n} |")
    lines.extend(
        [
            "",
            "## 逐题 Top-5 召回对照表",
            "",
            "| case_id | 金标切片 | Top-5（按排名） |",
            "|---|---|---|",
        ]
    )
    for case, row in zip(cases, report.results, strict=True):
        if case.expected_chunk_ids:
            hits = row.traces[-1].retrieved_chunks[:5]
            ranked = ", ".join(h.chunk_id for h in hits) or "—"
            lines.append(
                f"| {case.case_id} | {', '.join(case.expected_chunk_ids)} | {ranked} |"
            )
    return lines


def full_lines(report: EvalReport) -> list[str]:
    lines = [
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
            "无适用样本记为 N/A。多轮按最后一轮计算检索，耗时和消耗累计各轮。成功成本为全部管线 Token 除以成功题数。",
            f"Judge 实际评分 {sum(r.judge is not None for r in report.results)} 题。",
            "",
            "| 指标 | 值 |",
            "|---|---:|",
        ]
    )
    for key, value in report.model_dump(exclude={"results", "buckets"}).items():
        lines.append(
            f"| {key} | {value:.6g} |" if value is not None else f"| {key} | N/A |"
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


def v0_pipeline(settings: Settings, retrieval_only: bool = False) -> PipelineFn:
    from cxsim_agent.clients import OpenAICompatLLMClient, SiliconFlowEmbeddingClient
    from cxsim_agent.pipelines.v0_naive import run_v0
    from cxsim_agent.retrieval.vector_store import VectorStore

    store = VectorStore(
        SiliconFlowEmbeddingClient(settings), settings.siliconflow_model_name
    )
    store.index_corpus(CORPUS)
    llm = None if retrieval_only else OpenAICompatLLMClient(settings)
    return partial(run_v0, store=store, llm=llm, settings=settings)


def main(
    argv: list[str] | None = None,
    *,
    pipeline: PipelineFn | None = None,
    judge: JudgeClient | None = None,
) -> EvalReport:
    parser = argparse.ArgumentParser(
        description="V0 评测。真实管线使用 Embedding 与 LLM 服务。"
    )
    parser.add_argument("--split", choices=["dev", "heldout"], default="dev")
    parser.add_argument("--pipeline", choices=["v0"], default="v0")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--no-acl", action="store_true", help="仅限本地模拟对照实验")
    group.add_argument(
        "--version-filter", action="store_true", help="ACL 后按业务日期筛选版本"
    )
    parser.add_argument(
        "--retrieval-only", action="store_true", help="仅评测检索，仍需 Embedding"
    )
    parser.add_argument("--no-judge", action="store_true", help="仅关闭语义评审")
    parser.add_argument("--output-dir", type=Path, default=Path("eval/reports"))
    parser.add_argument("--run-name")
    args = parser.parse_args(argv)
    name = (
        args.run_name
        or f"{args.pipeline}-{args.split}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    )
    if Path(name).name != name:
        parser.error("run-name 不得包含路径")
    cases = load_cases(args.split)
    chunks = {c.chunk_id: c for c in load_corpus(CORPUS)[1]}
    if args.no_judge or args.retrieval_only:
        judge = None
    elif judge is None:
        judge = LLMJudgeClient(Settings())
    if pipeline is None:
        settings = Settings()
        settings.retrieval.acl_prefilter = not args.no_acl
        settings.retrieval.use_version_filter = args.version_filter
        if args.no_acl:
            print("警告：ACL 已关闭，模拟受限内容可能发给生成模型。", file=sys.stderr)
        pipeline = v0_pipeline(settings, retrieval_only=args.retrieval_only)
    report = summarize(
        [
            run_case(case, pipeline, chunks, judge, retrieval_only=args.retrieval_only)
            for case in cases
        ]
    )
    description = (
        f"{args.pipeline} · {args.split} · ACL={not args.no_acl} · Judge={judge is not None}"
        f" · use_version_filter={args.version_filter} · retrieval_only={args.retrieval_only}"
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
