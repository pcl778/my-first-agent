import argparse
import json
import sys
from pathlib import Path

import httpx

from .clients import OpenAICompatLLMClient, SiliconFlowEmbeddingClient
from .config import Settings
from .pipelines.v0_naive import run_v0
from .retrieval.vector_store import VectorStore
from .schemas import QueryRequest, UserIdentity


def main() -> None:
    parser = argparse.ArgumentParser(prog="cxsim")
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index")
    index.add_argument("--force", action="store_true")
    ask = commands.add_parser("ask")
    ask.add_argument(
        "--role",
        required=True,
        choices=["staff", "fab_eng", "fae_sales", "rd_core", "exec"],
    )
    ask.add_argument(
        "--no-acl", action="store_true", help="仅限本地模拟语料越权对照实验"
    )
    ask.add_argument("--show-trace", action="store_true")
    ask.add_argument("question")
    args = parser.parse_args()
    try:
        settings = Settings()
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
        request = QueryRequest(question=args.question, user=user, thread_id="cli")
        response, trace = run_v0(
            request, store, OpenAICompatLLMClient(settings), settings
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
