import argparse
import json
import sys
from pathlib import Path

import httpx

from .clients import OpenAICompatLLMClient, SiliconFlowEmbeddingClient
from .config import Settings
from .pipelines.v0_naive import run_v0
from .pipelines.v2_graph import run_v2
from .pipelines.v3_router import run_v3
from .retrieval.vector_store import VectorStore
from .schemas import QueryRequest, UserIdentity


def main() -> None:
    parser = argparse.ArgumentParser(prog="cxsim")
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index")
    index.add_argument("--force", action="store_true")
    ask = commands.add_parser("ask")
    ask.add_argument("--pipeline", choices=["v0", "v2", "v3"], default="v0")
    ask.add_argument(
        "--role",
        required=True,
        choices=["staff", "fab_eng", "fae_sales", "rd_core", "exec"],
    )
    ask.add_argument(
        "--no-acl", action="store_true", help="仅限本地模拟语料越权对照实验"
    )
    ask.add_argument("--evidence-gate", action="store_true")
    ask.add_argument("--acl-probe", action="store_true")
    ask.add_argument("--citation-check", action="store_true")
    ask.add_argument("--citation-mode", choices=["quote", "lite"], default="quote")
    for flag in ("version-filter", "title-enrichment", "bm25"):
        ask.add_argument(f"--{flag}", action=argparse.BooleanOptionalAction)
    ask.add_argument("--rerank", action=argparse.BooleanOptionalAction)
    ask.add_argument("--rerank-candidates", type=int, default=10)
    ask.add_argument("--show-trace", action="store_true")
    ask.add_argument("--thread-id", default="cli")
    ask.add_argument("--checkpoint-db", type=str, default=None)
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--multi-step", action="store_true")
    ask.add_argument("--multi-step-mode", choices=["citation_hop", "agent_tool"], default="citation_hop")
    ask.add_argument("--max-search-calls", type=int, default=2)
    ask.add_argument("--calculator", action="store_true")
    ask.add_argument("--clarification", action="store_true")
    ask.add_argument("--max-calc-calls", type=int, default=2)
    ask.add_argument("--max-context-chunks", type=int, default=10)
    ask.add_argument("question")
    serve = commands.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "serve":
        import uvicorn

        from .service.app import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)
        return
    if args.command == "ask" and args.top_k < 1:
        parser.error("--top-k 必须 >= 1")
    if args.command == "ask":
        if args.max_context_chunks < 1:
            parser.error("--max-context-chunks 必须 >= 1")
        if args.max_search_calls < 1 or args.max_search_calls > 5:
            parser.error("--max-search-calls 必须在 1 到 5 之间")
        if args.max_calc_calls < 1 or args.max_calc_calls > 5:
            parser.error("--max-calc-calls 必须在 1 到 5 之间")
        if args.calculator and args.pipeline == "v0":
            parser.error("--calculator 只能配合 --pipeline v2/v3")
        if args.clarification and args.pipeline == "v0":
            parser.error("--clarification 只能配合 --pipeline v2/v3")
        if args.checkpoint_db and args.pipeline == "v0":
            parser.error("--checkpoint-db 只能配合 --pipeline v2/v3")
        if args.multi_step and args.pipeline == "v0":
            parser.error("--multi-step 只能配合 --pipeline v2/v3")
        if args.multi_step and args.max_context_chunks < args.top_k:
            parser.error("--max-context-chunks 不能小于 --top-k")
        if args.rerank_candidates < 1:
            parser.error("--rerank-candidates 必须 >= 1")
        if args.acl_probe and not args.evidence_gate:
            parser.error("--acl-probe 需要同时指定 --evidence-gate")
        if (
            args.bm25
            or args.version_filter
            or args.rerank
            or args.evidence_gate
            or args.acl_probe
            or args.citation_check
        ) and args.no_acl:
            parser.error("--no-acl 不能与混合检索、重排、版本过滤或 V1.6/V1.7 开关同时开启")
        if args.rerank and args.rerank_candidates < args.top_k:
            parser.error("--rerank-candidates 不能小于 --top-k")
        if args.pipeline in ("v2", "v3") and (args.no_acl or args.rerank or args.citation_check):
            parser.error("V2/V3 不支持 --no-acl、--rerank 或 --citation-check")
    try:
        settings = Settings()
        if args.command == "ask":
            settings.retrieval.top_k = args.top_k
            settings.retrieval.rerank_candidates = args.rerank_candidates
            for flag in ("version_filter", "title_enrichment", "bm25", "rerank"):
                value = getattr(args, flag)
                if value is not None:
                    setattr(settings.retrieval, f"use_{flag}", value)
            settings.retrieval.use_evidence_gate = args.evidence_gate
            settings.retrieval.use_acl_probe = args.acl_probe
            settings.generation.use_citation_check = args.citation_check
            settings.generation.citation_mode = args.citation_mode
            settings.agent.use_multi_step = args.multi_step
            settings.agent.multi_step_mode = args.multi_step_mode
            settings.agent.max_context_chunks = args.max_context_chunks
            settings.agent.max_search_calls = args.max_search_calls
            settings.agent.use_calculator = args.calculator
            settings.agent.use_clarification = args.clarification
            settings.agent.max_calc_calls = args.max_calc_calls
            settings.agent.checkpoint_db_path = args.checkpoint_db
            if args.no_acl and (
                settings.retrieval.use_bm25
                or settings.retrieval.use_version_filter
                or settings.retrieval.use_rerank
                or settings.retrieval.use_evidence_gate
                or settings.retrieval.use_acl_probe
                or settings.generation.use_citation_check
            ):
                parser.error("--no-acl 不能与混合检索、重排、版本过滤或 V1.6/V1.7 开关同时开启")
        store = VectorStore(
            SiliconFlowEmbeddingClient(settings),
            settings.siliconflow_model_name,
            use_title_enrichment=settings.retrieval.use_title_enrichment,
        )
        cached = store.index_corpus(
            Path("data/corpus"), force_rebuild=args.command == "index" and args.force
        )
        if args.command == "index":
            print(
                f"文档 {len(store.docs)}，切片 {len(store.chunks)}，缓存命中={cached}，"
                f"重新向量化 {0 if cached else len(store.chunks)}"
            )
            return
        settings.retrieval.acl_prefilter = not args.no_acl
        if args.no_acl:
            print(
                "警告：本次模拟对照已关闭 ACL，受限片段可能发送给模型并显示。",
                file=sys.stderr,
            )
        groups = ["staff"] if args.role == "staff" else ["staff", args.role]
        user = UserIdentity(user_id=args.role, tenant_id="cxsim", groups=groups)
        request = QueryRequest(question=args.question, user=user, thread_id=args.thread_id)
        response, trace = (
            run_v3(request, store, OpenAICompatLLMClient(settings), settings)
            if args.pipeline == "v3" else
            run_v2(request, store, OpenAICompatLLMClient(settings), settings)
            if args.pipeline == "v2" else
            run_v0(request, store, OpenAICompatLLMClient(settings), settings)
        )
        print(response.model_dump_json(indent=2))
        if args.show_trace:
            summary = trace.model_dump(
                include={
                    "request_id",
                    "route_taken",
                    "internal_reason",
                    "retrieved_chunks",
                    "latency_ms",
                    "token_usage",
                    "llm_calls",
                    "steps",
                    "clarification_turns",
                    "node_trace",
                    "evidence_signals",
                    "tool_calls",
                    "citation_retries",
                    "citation_downgraded",
                    "citation_errors",
                }
            )
            print("InternalTrace", json.dumps(summary, ensure_ascii=False, indent=2))
    except httpx.HTTPStatusError as exc:
        parser.exit(
            1,
            f"模型请求失败，HTTP {exc.response.status_code}，{exc.request.url.path}\n",
        )
    except httpx.TimeoutException:
        parser.exit(1, "模型请求超时。\n")
    except httpx.RequestError as exc:
        parser.exit(1, f"模型连接失败（{type(exc).__name__}）。\n")
