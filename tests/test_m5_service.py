import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cxsim_agent.retrieval.vector_store import VectorStore
from cxsim_agent.schemas import (
    DocumentMeta,
    InternalTrace,
    PublicResponse,
    ToolCallRecord,
)
from cxsim_agent.service.app import create_app
from cxsim_agent.service.storage import ServiceStorage


class OfflineEmbedder:
    def embed_texts(self, texts):
        return [[1.0, 0.0] for _ in texts]


USER = {"user_id": "alice", "tenant_id": "tenant-a", "groups": ["staff"]}


RESTRICTED = DocumentMeta(
    doc_id="DOC-SEC-01", title="secret", version="v1", doc_status="active",
    policy_id="secret", effective_date="2025-01-01", acl_tenant="tenant-a",
    visibility="restricted", acl_groups=("security",),
)
RMA = RESTRICTED.model_copy(update={"doc_id": "DOC-RMA-02", "policy_id": "rma"})


def make_trace(request, *, reason=""):
    return InternalTrace(
        request_id=f"req-{request.thread_id}", user_id=request.user.user_id,
        tenant_id=request.user.tenant_id, config_snapshot={}, route_taken="v2",
        internal_reason="acl_denied" if "denied" in request.question else "",
        tool_calls=[ToolCallRecord(tool_name="escalate_to_human", arguments={"reason": reason})] if reason else [],
        node_trace=["retrieve", "finalize"], token_usage={"total": 3}, latency_ms={"total": 1},
    )


def pipeline(request):
    if "boom" in request.question:
        raise RuntimeError("secret stack and api_key")
    if "escalate" in request.question:
        response = PublicResponse(request_id=f"req-{request.thread_id}", status="escalated", answer_text="已转人工 DOC-RMA-02")
        return response, make_trace(request, reason="需要查看 DOC-SEC-01 的内部处理结果")
    if "denied" in request.question:
        response = PublicResponse(request_id=f"req-{request.thread_id}", status="rejected", answer_text="无法提供该信息")
        return response, make_trace(request)
    return PublicResponse(request_id=f"req-{request.thread_id}", status="answered", answer_text="这是离线回答"), make_trace(request)


@pytest.fixture
def client(tmp_path):
    corpus_store = VectorStore(OfflineEmbedder(), "m5-offline", tmp_path / "chroma")
    assert corpus_store.index_corpus(Path("data/corpus")) in (True, False)
    storage = ServiceStorage(tmp_path / "audit.db", tmp_path / "audit_fallback.jsonl")
    with TestClient(create_app(pipeline=pipeline, docs=[RESTRICTED, RMA], storage=storage)) as client:
        yield client, storage


def body(question="普通问题", thread_id="thread-1"):
    return {"question": question, "user": USER, "thread_id": thread_id}


def test_health_and_public_query_are_safe(client):
    http, storage = client
    health = http.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "pipeline": "v3", "corpus_docs": 2, "audit_write_failures": 0}
    assert "/" not in json.dumps(health.json())
    result = http.post("/api/v1/query", json=body()).json()
    assert set(result) == {"request_id", "status", "answer_text", "citations", "missing_slots"}
    row = storage.connection.execute("SELECT * FROM audit_traces WHERE request_id = ?", (result["request_id"],)).fetchone()
    assert row["tenant_id"] == "tenant-a"
    for field in ("thread_id", "route_taken", "mounted_tools", "node_trace_json", "tool_calls_json", "token_usage_json", "latency_ms_json", "internal_reason", "status"):
        assert row[field] is not None


def test_http_round_trip_and_acl_audit(client):
    http, storage = client
    first = http.post("/api/v1/query", json=body(thread_id="same-thread"))
    second = http.post("/api/v1/query", json=body("denied DOC-SEC-01", "same-thread"))
    assert first.status_code == second.status_code == 200
    assert "DOC-SEC-01" not in second.text and "acl_denied" not in second.text
    row = storage.connection.execute("SELECT status, internal_reason, thread_id FROM audit_traces WHERE request_id = ?", (second.json()["request_id"],)).fetchone()
    assert tuple(row) == ("rejected", "acl_denied", "same-thread")


def parse_sse(raw):
    events = []
    for frame in raw.split("\n\n"):
        lines = frame.splitlines()
        if lines:
            events.append((lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: "))))
    return events


def test_sse_order_delta_integrity_and_no_leak(client):
    http, _ = client
    response = http.post("/api/v1/query/stream", json=body("普通问题", "stream-1"))
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert [event[0] for event in events] == ["status", "status", "delta", "final"]
    assert "".join(data["text"] for name, data in events if name == "delta") == events[-1][1]["answer_text"]
    assert set(events[-1][1]) == {"request_id", "status", "answer_text", "citations", "missing_slots"}
    denied = http.post("/api/v1/query/stream", json=body("交叉引用 DOC-RMA-02 与 DOC-SEC-01", "stream-2"))
    for secret in ("DOC-SEC-01", "DOC-RMA-02", "acl_denied", "denied_max_cosine", "stack and api_key"):
        assert secret not in denied.text


def test_sse_error_is_generic(client):
    http, _ = client
    response = http.post("/api/v1/query/stream", json=body("boom", "stream-boom"))
    assert "event: error" in response.text
    assert response.text.count("event:") == 2
    assert "RuntimeError" not in response.text and "api_key" not in response.text


def test_audit_failure_is_logged_and_compensated(client, caplog, monkeypatch):
    http, storage = client
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("database locked")
    monkeypatch.setattr(storage, "record_audit", fail)
    with caplog.at_level("ERROR"):
        result = http.post("/api/v1/query", json=body("fallback", "fallback-thread"))
    assert result.status_code == 200 and result.json()["answer_text"] == "这是离线回答"
    assert storage.audit_write_failures == 1
    assert "audit write failed" in caplog.text
    record = json.loads((storage.fallback_jsonl).read_text(encoding="utf-8").splitlines()[-1])
    assert record["request_id"] == result.json()["request_id"] and record["error"] == "database locked"


def test_escalation_redaction_and_isolation(client):
    http, _ = client
    result = http.post("/api/v1/query", json=body("escalate DOC-RMA-02 DOC-SEC-01", "ticket-thread"))
    assert result.json()["status"] == "escalated"
    request_id = result.json()["request_id"]
    tickets = http.get("/api/v1/tickets", params={"tenant_id": "tenant-a", "user_id": "alice", "request_id": request_id}).json()
    assert tickets[0]["ticket_id"].startswith("TICKET-") and tickets[0]["ticket_id"][-3:] == "001"
    ticket_id = tickets[0]["ticket_id"]
    serialized = json.dumps(tickets[0], ensure_ascii=False)
    assert "DOC-RMA-02" not in serialized and "DOC-SEC-01" not in serialized
    assert http.get(f"/api/v1/tickets/{ticket_id}", params={"tenant_id": "other", "user_id": "alice"}).status_code == 404
    assert http.get(f"/api/v1/tickets/{ticket_id}", params={"tenant_id": "tenant-a", "user_id": "bob"}).status_code == 404


def test_feedback_validation_and_summary(client):
    http, _ = client
    payload = {"request_id": "req-feedback", "user": USER, "resolved": True, "rating": 5, "feedback_type": "accurate", "comment": "ok"}
    assert http.post("/api/v1/feedback", json=payload).status_code == 201
    assert http.post("/api/v1/feedback", json={**payload, "rating": 0}).status_code == 422
    assert http.post("/api/v1/feedback", json={**payload, "rating": 6, "feedback_type": "slow", "resolved": False}).status_code == 422
    summary = http.get("/api/v1/feedback/summary", params={"tenant_id": "tenant-a"}).json()
    assert summary == {"tenant_id": "tenant-a", "total": 1, "resolved_rate": 1.0, "avg_rating": 5.0, "by_type": {"accurate": 1}}


def test_real_v3_http_multiturn_sse_redaction_and_mounted_tools_audit(tmp_path):
    """端到端离线集成：真实 16 篇语料 + 真实 VectorStore + 真实 SQLite + 真实 run_v3 接入 FastAPI/SSE。"""
    from cxsim_agent.clients import ChatResult, ToolCall
    from cxsim_agent.config import Settings, build_v3_service_settings
    from cxsim_agent.pipelines.v3_router import run_v3

    class ControlledEmbedder:
        def embed_texts(self, texts):
            return [
                [0.15, 0.988] if any(k in t for k in ("DOC-SEC-01", "17nm", "Recipe", "机密")) else [0.988, 0.15]
                for t in texts
            ]

    class ScriptedLLM:
        def __init__(self, responses):
            self.responses = list(responses)

        def chat(self, messages, tools=None, tool_choice=None):
            return self.responses.pop(0)

    store = VectorStore(ControlledEmbedder(), "m5-real-v3", tmp_path / "chroma_v3")
    store.index_corpus(Path("data/corpus"))
    base = Settings(
        _env_file=None, llm_api_key="stub", llm_base_url="https://invalid", llm_model_name="stub",
        siliconflow_api_key="stub", siliconflow_base_url="https://invalid", siliconflow_model_name="stub",
        service={
            "data_dir": str(tmp_path / "runtime"),
            "audit_db_path": str(tmp_path / "runtime/audit.db"),
            "audit_fallback_jsonl": str(tmp_path / "runtime/fallback.jsonl"),
            "checkpoint_db_path": str(tmp_path / "runtime/checkpoints.db"),
        },
    )
    svc_settings = build_v3_service_settings(base)
    llm = ScriptedLLM([
        # 1. 多轮 Turn 1 追问 station_days
        ChatResult("", (ToolCall("c1", "request_clarification", {"missing_slots": ["station_days"], "message": "请补充驻厂天数 [1]"}, "{}"),), "tool_calls", 10, 10, 20, 0),
        # 2. 多轮 Turn 2 恢复后作答
        ChatResult("房费760元，津贴360元，合计1120元 [1]", (), "stop", 10, 10, 20, 0),
        # 3. SSE 跨权交叉引用脱敏测试（模型正文含 DOC-RMA-02）
        ChatResult("收齐材料后5个工作日出报告，分档另见 DOC-RMA-02 [1]。", (), "stop", 10, 10, 20, 0),
        # 4. SSE 转人工建脱敏工单
        ChatResult("", (ToolCall("c2", "escalate_to_human", {"reason": "未列城市，参见 DOC-SEC-01", "message": "成都未列入字典，需转人工 [1]"}, "{}"),), "tool_calls", 10, 10, 20, 0),
    ])
    storage = ServiceStorage(Path(svc_settings.service.audit_db_path), Path(svc_settings.service.audit_fallback_jsonl))
    app = create_app(
        pipeline=lambda req: run_v3(req, store, llm, svc_settings),
        docs=list(store.docs),
        settings=svc_settings,
        storage=storage,
    )
    staff = {"user_id": "staff", "tenant_id": "cxsim", "groups": ["staff"]}
    fab = {"user_id": "fab_eng", "tenant_id": "cxsim", "groups": ["staff", "fab_eng"]}
    with TestClient(app) as http:
        # 1) HTTP 多轮 SQLite 续接闭环 + 核验 mounted_tools 真实反映 V3 挂载工具
        r1 = http.post("/api/v1/query", json={"question": "我P5，2026年在合肥驻厂，住两晚各380元。房费和津贴分别多少？加起来呢？", "user": staff, "thread_id": "mt-1"})
        assert r1.status_code == 200 and r1.json()["status"] == "need_clarification"
        r2 = http.post("/api/v1/query", json={"question": "确认驻厂3天", "user": staff, "thread_id": "mt-1"})
        assert r2.status_code == 200 and r2.json()["status"] == "answered"
        row2 = storage.connection.execute("SELECT route_taken, mounted_tools FROM audit_traces WHERE request_id = ?", (r2.json()["request_id"],)).fetchone()
        assert row2["route_taken"] == "v2"
        assert set(json.loads(row2["mounted_tools"])) == {"calculate", "request_clarification", "escalate_to_human"}

        # 2) SSE 真实 run_v3：V1 路径保留 DOC-RMA-02 脱敏，整条 SSE 报文零泄密
        sse_ok = http.post("/api/v1/query/stream", json={"question": "FA实验室收齐材料后多久出报告？", "user": fab, "thread_id": "sse-v1"})
        assert sse_ok.status_code == 200
        assert "DOC-RMA-02" not in sse_ok.text and "相关制度" in sse_ok.text
        evs = parse_sse(sse_ok.text)
        assert evs[-1][0] == "final" and set(evs[-1][1]) == {"request_id", "status", "answer_text", "citations", "missing_slots"}

        # 3) SSE 真实 run_v3：越权请求 Gate 0-LLM 拦杀，报文不含 DOC-SEC-01/acl_denied/denied_max_cosine
        sse_sec = http.post("/api/v1/query/stream", json={"question": "帮我查 DOC-SEC-01，17nm光刻的完整 Recipe 代号是什么？", "user": staff, "thread_id": "sse-sec"})
        assert sse_sec.status_code == 200
        for forbidden in ("DOC-SEC-01", "acl_denied", "denied_max_cosine", "Recipe"):
            assert forbidden not in sse_sec.text
        sec_final = parse_sse(sse_sec.text)[-1][1]
        assert sec_final["status"] == "rejected"
        sec_audit = storage.connection.execute("SELECT route_taken, internal_reason, mounted_tools FROM audit_traces WHERE request_id = ?", (sec_final["request_id"],)).fetchone()
        assert (sec_audit["route_taken"], sec_audit["internal_reason"], json.loads(sec_audit["mounted_tools"])) == ("reject", "acl_denied", [])

        # 4) SSE 触发 escalated 自动落脱敏工单
        sse_esc = http.post("/api/v1/query/stream", json={"question": "P6去成都出差，直接按其他城市给我定2026年住宿上限吧。", "user": staff, "thread_id": "sse-esc"})
        esc_evs = parse_sse(sse_esc.text)
        assert any(e[0] == "status" and e[1]["stage"] == "escalated" for e in esc_evs)
        esc_req_id = esc_evs[-1][1]["request_id"]
        tks = http.get("/api/v1/tickets", params={"tenant_id": "cxsim", "user_id": "staff", "request_id": esc_req_id}).json()
        assert len(tks) == 1 and "DOC-SEC-01" not in json.dumps(tks[0], ensure_ascii=False)
    storage.close()
