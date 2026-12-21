import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from ..clients import OpenAICompatLLMClient, SiliconFlowEmbeddingClient
from ..config import ServiceConfig, Settings, build_v3_service_settings
from ..pipelines.v3_router import run_v3
from ..retrieval.vector_store import VectorStore
from ..schemas import PublicResponse, QueryRequest
from .schemas import (
    FeedbackRequest,
    FeedbackResponse,
    FeedbackSummary,
    HealthResponse,
    TicketRecord,
)
from .storage import ServiceStorage

SAFE_ERROR = "服务暂时不可用，请稍后重试"


def _event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(*, pipeline=None, docs=None, settings=None, storage=None) -> FastAPI:
    state: dict = {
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
        if state["storage"] is None:
            service = state["settings"].service if state["settings"] is not None else ServiceConfig()
            audit_db = Path(service.audit_db_path or f"{service.data_dir}/audit.db")
            fallback = Path(service.audit_fallback_jsonl or f"{service.data_dir}/audit_fallback.jsonl")
            state["storage"] = ServiceStorage(audit_db, fallback)
            state["owns_storage"] = True
        try:
            yield
        finally:
            if state["owns_storage"] and state["storage"] is not None:
                state["storage"].close()

    app = FastAPI(title="CXSim Enterprise Knowledge Assistant", lifespan=lifespan)

    @app.get("/health", response_model=HealthResponse)
    def health():
        return HealthResponse(
            status="ok",
            pipeline="v3",
            corpus_docs=len(state["docs"]),
            audit_write_failures=getattr(state["storage"], "audit_write_failures", 0),
        )

    def execute(request: QueryRequest):
        try:
            return state["pipeline"](request)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=SAFE_ERROR) from exc

    @app.post("/api/v1/query", response_model=PublicResponse)
    def query(request: QueryRequest, background_tasks: BackgroundTasks):
        response, trace = execute(request)
        if response.status == "escalated":
            state["storage"].create_ticket(
                request=request, response=response, trace=trace, docs=state["docs"]
            )
        background_tasks.add_task(
            state["storage"].record_audit_safe,
            trace,
            status=response.status,
            thread_id=request.thread_id,
        )
        return response

    @app.post("/api/v1/query/stream")
    async def query_stream(request: QueryRequest):
        async def generate():
            yield _event("status", {"stage": "retrieving", "message": "检索中"})
            response = None
            trace = None
            try:
                response, trace = await run_in_threadpool(state["pipeline"], request)
                if response.status == "escalated":
                    await run_in_threadpool(
                        state["storage"].create_ticket,
                        request=request,
                        response=response,
                        trace=trace,
                        docs=state["docs"],
                    )
                stage = {
                    "need_clarification": ("clarifying", "需要补充参数"),
                    "escalated": ("escalated", "已转人工"),
                }.get(response.status, ("verifying", "正在核对信息"))
                yield _event("status", {"stage": stage[0], "message": stage[1]})
                for start in range(0, len(response.answer_text), 32):
                    yield _event("delta", {"text": response.answer_text[start:start + 32]})
                yield _event("final", response.model_dump(mode="json"))
            except Exception:  # noqa: BLE001
                yield _event("error", {"message": SAFE_ERROR})
            finally:
                if trace is not None and response is not None:
                    await run_in_threadpool(
                        state["storage"].record_audit_safe,
                        trace,
                        status=response.status,
                        thread_id=request.thread_id,
                    )

        return StreamingResponse(generate(), media_type="text/event-stream")

    @app.get("/api/v1/tickets", response_model=list[TicketRecord])
    def tickets(tenant_id: str, user_id: str, request_id: str | None = None):
        return state["storage"].list_tickets(
            tenant_id=tenant_id, user_id=user_id, request_id=request_id
        )

    @app.get("/api/v1/tickets/{ticket_id}", response_model=TicketRecord)
    def ticket(ticket_id: str, tenant_id: str, user_id: str):
        result = state["storage"].get_ticket(ticket_id, tenant_id=tenant_id, user_id=user_id)
        if result is None:
            raise HTTPException(status_code=404, detail="工单不存在")
        return result

    @app.post("/api/v1/feedback", response_model=FeedbackResponse, status_code=201)
    def feedback(payload: FeedbackRequest):
        return state["storage"].record_feedback(payload)

    @app.get("/api/v1/feedback/summary", response_model=FeedbackSummary)
    def feedback_summary(tenant_id: str = Query(...)):
        return state["storage"].feedback_summary(tenant_id)

    return app


app = create_app()
