import json

import pytest
from fastapi.testclient import TestClient

from cxsim_agent.schemas import (
    ChunkHit,
    DocumentMeta,
    InternalTrace,
    PublicResponse,
    ToolCallRecord,
)
from cxsim_agent.service.app import create_app
from cxsim_agent.service.auth import AuthRegistry
from cxsim_agent.service.storage import ServiceStorage

STAFF_A = {"user_id": "alice", "tenant_id": "tenant-a", "groups": ["staff"]}
ADMIN_A = {"user_id": "admin-a", "tenant_id": "tenant-a", "groups": ["staff", "admin"]}
ADMIN_B = {"user_id": "admin-b", "tenant_id": "tenant-b", "groups": ["staff", "admin"]}

DOC = DocumentMeta(
    doc_id="DOC-ADM-01", title="cleanroom", version="v1", doc_status="active",
    policy_id="adm-01", effective_date="2025-01-01", acl_tenant="tenant-a",
    visibility="tenant_public", acl_groups=(),
)


def fake_pipeline(request):
    req_id = f"req-{request.thread_id}-{abs(hash(request.question)) % 10000}"
    if "底价" in request.question:
        response = PublicResponse(request_id=req_id, status="rejected", answer_text="当前授权资料不足，无法提供该信息。")
        trace = InternalTrace(
            request_id=req_id,
            user_id=request.user.user_id,
            tenant_id=request.user.tenant_id,
            config_snapshot={"llm_api_key": "should-never-appear"},
            route_taken="reject",
            internal_reason="acl_denied",
            llm_calls=0,
            steps=0,
            node_trace=["prepare_turn", "retrieve", "evidence_gate", "post_reject_audit", "finalize"],
            evidence_signals={
                "gate_allow": False,
                "auth_max_cosine": 0.41,
                "denied_max_cosine": 0.72,
                "cos_margin": 0.31,
                "acl_probe_hit": True,
                "tools_schema_attached": False,
                "probe_source": "gate_rejected",
            },
            token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0},
            latency_ms={"retrieval_ms": 14.5, "generation_ms": 0.0, "audit_ms": 3.2, "total_ms": 19.1},
        )
        return response, trace

    response = PublicResponse(request_id=req_id, status="answered", answer_text="答案已核算为 760.00 元 [1]")
    trace = InternalTrace(
        request_id=req_id,
        user_id=request.user.user_id,
        tenant_id=request.user.tenant_id,
        config_snapshot={"secret_sentinel": "DO_NOT_LEAK"},
        route_taken="v2",
        internal_reason="",
        llm_calls=2,
        steps=2,
        node_trace=["prepare_turn", "retrieve", "evidence_gate", "route_request", "agent_step", "tool_exec", "agent_step", "finalize"],
        tool_calls=[
            ToolCallRecord(
                tool_name="calculate",
                arguments={"items": [{"label": "两晚房费", "expression": "380 * 2", "round_digits": 2}]},
                result={"results": [{"label": "两晚房费", "expression": "380 * 2", "value": "760.00", "inexact": False}]},
            )
        ],
        retrieved_chunks=[ChunkHit(chunk_id="DOC-ADM-01#1", doc_id="DOC-ADM-01", score=0.0327)],
        evidence_signals={
            "router_decision": "v2",
            "router_reasons": "numeric_calculation",
            "mounted_tools": "calculate,request_clarification,escalate_to_human",
            "tools_schema_attached": True,
            "auth_max_cosine": 0.78,
            "auth_max_coverage": 0.65,
        },
        token_usage={"prompt_tokens": 900, "completion_tokens": 120, "total_tokens": 1020, "reasoning_tokens": 40},
        latency_ms={"retrieval_ms": 22.4, "generation_ms": 1350.8, "audit_ms": 0.0, "total_ms": 1400.2},
    )
    return response, trace


@pytest.fixture
def client(tmp_path):
    registry = AuthRegistry({
        "alice-key": {"user": STAFF_A},
        "admin-a-key": {"user": ADMIN_A, "is_admin": True},
        "admin-b-key": {"user": ADMIN_B, "is_admin": True},
    })
    storage = ServiceStorage(tmp_path / "audit.db", tmp_path / "audit_fallback.jsonl")
    app = create_app(pipeline=fake_pipeline, docs=[DOC], storage=storage, auth_registry=registry)
    with TestClient(app) as http:
        yield http
    storage.close()


def test_frontend_static_routes_served(client):
    home = client.get("/")
    assert home.status_code == 200
    assert "text/html" in home.headers["content-type"]
    assert "no-cache" in home.headers.get("cache-control", "")
    assert "鑫存半导体" in home.text and "/static/app.js" in home.text

    for asset in ("/static/styles.css", "/static/app.js", "/static/benchmarks.js"):
        res = client.get(asset)
        assert res.status_code == 200 and len(res.text) > 100


def test_admin_traces_rbac_and_tenant_isolation(client):
    resp = client.post(
        "/api/v1/query",
        headers={"X-API-Key": "alice-key"},
        json={"question": "查询 BID-K72 底价", "thread_id": "t-acl"},
    )
    assert resp.status_code == 200
    public_body = resp.json()
    assert set(public_body) == {"request_id", "status", "answer_text", "citations", "missing_slots"}
    assert "acl_denied" not in resp.text
    req_id = public_body["request_id"]

    # Missing key -> 401
    assert client.get("/api/v1/admin/traces").status_code == 401
    assert client.get(f"/api/v1/admin/traces/{req_id}").status_code == 401

    # Non-admin staff -> 403
    assert client.get("/api/v1/admin/traces", headers={"X-API-Key": "alice-key"}).status_code == 403
    assert client.get(f"/api/v1/admin/traces/{req_id}", headers={"X-API-Key": "alice-key"}).status_code == 403

    # Cross-tenant admin -> empty list & 404 detail
    other_list = client.get("/api/v1/admin/traces", headers={"X-API-Key": "admin-b-key"})
    assert other_list.status_code == 200 and other_list.json() == []
    assert client.get(f"/api/v1/admin/traces/{req_id}", headers={"X-API-Key": "admin-b-key"}).status_code == 404

    # Same-tenant admin -> 200 curated audit fields, no config_snapshot / secrets
    detail = client.get(f"/api/v1/admin/traces/{req_id}", headers={"X-API-Key": "admin-a-key"})
    assert detail.status_code == 200
    payload = detail.json()
    assert payload["request_id"] == req_id
    assert payload["route_taken"] == "reject"
    assert payload["internal_reason"] == "acl_denied"
    assert payload["llm_calls"] == 0
    assert payload["evidence_signals"]["acl_probe_hit"] is True
    assert "config_snapshot" not in payload
    assert "should-never-appear" not in detail.text


def test_sse_records_audit_before_final_and_supports_filters(client):
    with client.stream(
        "POST",
        "/api/v1/query/stream",
        headers={"X-API-Key": "alice-key"},
        json={"question": "计算两晚房费 380*2", "thread_id": "t-calc"},
    ) as stream:
        assert stream.status_code == 200
        raw = "".join(stream.iter_text())

    events = {}
    for frame in raw.split("\n\n"):
        lines = [line for line in frame.splitlines() if line]
        if len(lines) >= 2 and lines[0].startswith("event: ") and lines[1].startswith("data: "):
            events[lines[0].removeprefix("event: ")] = json.loads(lines[1].removeprefix("data: "))

    assert "final" in events
    final_data = events["final"]
    assert set(final_data) == {"request_id", "status", "answer_text", "citations", "missing_slots"}
    req_id = final_data["request_id"]

    # Immediate trace fetch right after SSE final succeeds without retry
    detail = client.get(f"/api/v1/admin/traces/{req_id}", headers={"X-API-Key": "admin-a-key"})
    assert detail.status_code == 200
    trace = detail.json()
    assert trace["route_taken"] == "v2"
    assert trace["mounted_tools"] == ["calculate", "request_clarification", "escalate_to_human"]
    assert trace["tool_calls"][0]["tool_name"] == "calculate"
    assert trace["latency_ms"]["total_ms"] == pytest.approx(1400.2)
    assert "DO_NOT_LEAK" not in detail.text

    # Add a second thread and verify thread_id & limit query params
    client.post(
        "/api/v1/query",
        headers={"X-API-Key": "alice-key"},
        json={"question": "查询 BID-K72 底价", "thread_id": "t-other"},
    )
    filtered = client.get("/api/v1/admin/traces?thread_id=t-calc", headers={"X-API-Key": "admin-a-key"})
    assert filtered.status_code == 200
    assert [row["request_id"] for row in filtered.json()] == [req_id]

    limited = client.get("/api/v1/admin/traces?limit=1", headers={"X-API-Key": "admin-a-key"})
    assert limited.status_code == 200 and len(limited.json()) == 1
    assert client.get("/api/v1/admin/traces?limit=0", headers={"X-API-Key": "admin-a-key"}).status_code == 422
    assert client.get("/api/v1/admin/traces?limit=101", headers={"X-API-Key": "admin-a-key"}).status_code == 422
