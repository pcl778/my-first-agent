import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ..clients import OpenAICompatLLMClient, SiliconFlowEmbeddingClient
from ..config import ServiceConfig, Settings, build_v3_service_settings
from ..pipelines.v3_router import run_v3
from ..retrieval.vector_store import VectorStore
from ..schemas import PublicResponse, QueryRequest
from .auth import AuthPrincipal, AuthRegistry
from .schemas import (
    AuditTraceRecord,
    FeedbackRequest,
    FeedbackResponse,
    FeedbackSummary,
    HealthResponse,
    ResolveTicketRequest,
    ServiceFeedbackRequest,
    ServiceQueryRequest,
    TicketRecord,
)
from .storage import ServiceStorage

SAFE_ERROR = "服务暂时不可用，请稍后重试"
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class EscalatedResponse(PublicResponse):
    ticket_id: str


def create_app(*, pipeline=None, docs=None, settings=None, storage=None, auth_registry=None) -> FastAPI:
    if pipeline is not None and auth_registry is None:
        auth_registry = AuthRegistry(settings.service.api_keys_json if settings else None)
    state: dict = {
        "auth": auth_registry,
        "pipeline": pipeline,
        "docs": list(docs or []),
        "storage": storage,
        "settings": settings,
        "owns_storage": False,
    }

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["pipeline"] is None:
            base = state["settings"] or Settings()
            service_settings = build_v3_service_settings(base)
            store = VectorStore(
                SiliconFlowEmbeddingClient(service_settings),
                service_settings.siliconflow_model_name,
                use_title_enrichment=service_settings.retrieval.use_title_enrichment,
            )
            store.index_corpus(Path("data/corpus"))
            state["docs"] = list(store.docs)
            llm = OpenAICompatLLMClient(service_settings)
            state["settings"] = service_settings
            state["pipeline"] = lambda request: run_v3(request, store, llm, service_settings)
        service = state["settings"].service if state["settings"] is not None else ServiceConfig()
        if state["auth"] is None:
            state["auth"] = AuthRegistry(service.api_keys_json)
        if state["storage"] is None or state["owns_storage"]:
            audit_db = Path(service.audit_db_path or f"{service.data_dir}/audit.db")
            fallback = Path(service.audit_fallback_jsonl or f"{service.data_dir}/audit_fallback.jsonl")
            candidates = Path(service.candidate_cases_jsonl or f"{service.data_dir}/candidate_cases.jsonl")
            state["storage"] = ServiceStorage(audit_db, fallback, candidates)
            state["owns_storage"] = True
        try:
            yield
        finally:
            if state["owns_storage"] and state["storage"] is not None:
                state["storage"].close()

    app = FastAPI(title="CXSim Enterprise Knowledge Assistant", lifespan=lifespan)
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(404, "前端资源未就绪")
        return FileResponse(index_file, headers={"Cache-Control": "no-cache"})

    @app.get("/health", response_model=HealthResponse)
    def health():
        return HealthResponse(
            status="ok",
            pipeline="v3",
            corpus_docs=len(state["docs"]),
            audit_write_failures=getattr(state["storage"], "audit_write_failures", 0),
        )

    def authenticate(x_api_key: str | None = Header(None)) -> AuthPrincipal:
        principal = state["auth"].resolve(x_api_key)
        if principal is None:
            raise HTTPException(401, "身份验证失败")
        return principal

    Caller = Annotated[AuthPrincipal, Depends(authenticate)]

    def admin(principal: Caller) -> AuthPrincipal:
        if not principal.is_admin:
            raise HTTPException(403, "需要管理员权限")
        return principal

    Administrator = Annotated[AuthPrincipal, Depends(admin)]

    def execute(payload: ServiceQueryRequest, principal: AuthPrincipal):
        request = QueryRequest(question=payload.question, thread_id=payload.thread_id, user=principal.user)
        try:
            response, trace = state["pipeline"](request)
        except httpx.TimeoutException as exc:
            raise HTTPException(504, SAFE_ERROR) from exc
        except Exception as exc:
            raise HTTPException(502, SAFE_ERROR) from exc
        if response.status == "escalated":
            try:
                ticket = state["storage"].create_ticket(
                    request=request, response=response, trace=trace, docs=state["docs"],
                    idempotency_key=payload.idempotency_key,
                )
            except Exception as exc:
                raise HTTPException(503, "转人工工单创建失败，请稍后重试") from exc
            response = EscalatedResponse(**response.model_dump(), ticket_id=ticket.ticket_id)
        return response, trace

    @app.post("/api/v1/query", response_model=EscalatedResponse | PublicResponse)
    def query(request: ServiceQueryRequest, background_tasks: BackgroundTasks, principal: Caller):
        response, trace = execute(request, principal)
        background_tasks.add_task(
            state["storage"].record_audit_safe,
            trace,
            status=response.status,
            thread_id=request.thread_id,
        )
        return response

    @app.post("/api/v1/query/stream")
    async def query_stream(request: ServiceQueryRequest, principal: Caller):
        async def generate():
            yield _event("status", {"stage": "retrieving", "message": "检索中"})
            response = None
            trace = None
            audit_recorded = False
            try:
                response, trace = await run_in_threadpool(execute, request, principal)
                stage = {
                    "need_clarification": ("clarifying", "需要补充参数"),
                    "escalated": ("escalated", "已转人工"),
                }.get(response.status, ("verifying", "正在核对信息"))
                yield _event("status", {"stage": stage[0], "message": stage[1]})
                for start in range(0, len(response.answer_text), 32):
                    yield _event("delta", {"text": response.answer_text[start:start + 32]})
                await run_in_threadpool(
                    state["storage"].record_audit_safe,
                    trace,
                    status=response.status,
                    thread_id=request.thread_id,
                )
                audit_recorded = True
                yield _event("final", response.model_dump(mode="json"))
            except Exception:  # noqa: BLE001
                yield _event("error", {"message": SAFE_ERROR})
            finally:
                if not audit_recorded and trace is not None and response is not None:
                    await run_in_threadpool(
                        state["storage"].record_audit_safe,
                        trace,
                        status=response.status,
                        thread_id=request.thread_id,
                    )

        return StreamingResponse(generate(), media_type="text/event-stream")

    @app.get("/api/v1/tickets", response_model=list[TicketRecord])
    def tickets(principal: Caller, request_id: str | None = None):
        return state["storage"].list_tickets(
            tenant_id=principal.user.tenant_id, user_id=principal.user.user_id, request_id=request_id
        )

    @app.get("/api/v1/tickets/{ticket_id}", response_model=TicketRecord)
    def ticket(ticket_id: str, principal: Caller):
        result = state["storage"].get_ticket(
            ticket_id, tenant_id=principal.user.tenant_id, user_id=principal.user.user_id
        )
        if result is None:
            raise HTTPException(status_code=404, detail="工单不存在")
        return result

    @app.get("/api/v1/admin/tickets", response_model=list[TicketRecord])
    def tenant_tickets(principal: Administrator, status: str | None = None):
        return state["storage"].list_tenant_tickets(principal.user.tenant_id, status)

    @app.post("/api/v1/tickets/{ticket_id}/resolve", response_model=TicketRecord)
    def resolve(ticket_id: str, payload: ResolveTicketRequest, principal: Administrator):
        try:
            result = state["storage"].resolve_ticket(
                ticket_id, tenant_id=principal.user.tenant_id, resolver_id=principal.user.user_id,
                **payload.model_dump(),
            )
        except Exception as exc:
            raise HTTPException(503, SAFE_ERROR) from exc
        if result is None:
            raise HTTPException(404, "工单不存在")
        return result

    @app.post("/api/v1/feedback", response_model=FeedbackResponse, status_code=201)
    def feedback(payload: ServiceFeedbackRequest, principal: Caller):
        if payload.ticket_id is not None and state["storage"].get_ticket(
            payload.ticket_id, tenant_id=principal.user.tenant_id, user_id=principal.user.user_id
        ) is None:
            raise HTTPException(404, "工单不存在")
        return state["storage"].record_feedback(FeedbackRequest(user=principal.user, **payload.model_dump()))

    @app.get("/api/v1/admin/traces", response_model=list[AuditTraceRecord])
    def admin_traces(
        principal: Administrator,
        limit: int = Query(default=20, ge=1, le=100),
        thread_id: str | None = None,
    ):
        return state["storage"].list_audit_traces(
            tenant_id=principal.user.tenant_id, limit=limit, thread_id=thread_id
        )

    @app.get("/api/v1/admin/traces/{request_id}", response_model=AuditTraceRecord)
    def admin_trace_detail(request_id: str, principal: Administrator):
        result = state["storage"].get_audit_trace(request_id, tenant_id=principal.user.tenant_id)
        if result is None:
            raise HTTPException(404, "审计轨迹不存在")
        return result

    @app.get("/api/v1/feedback/summary", response_model=FeedbackSummary)
    def feedback_summary(principal: Administrator):
        return state["storage"].feedback_summary(principal.user.tenant_id)

    return app


app = create_app()
