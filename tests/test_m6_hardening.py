import json
import re
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from test_m5_service import parse_sse, pipeline
from test_v2_3_b_sqlite_memory import (
    FakeLLM,
    FakeStore,
    request,
    result,
    settings,
    tool,
)

from cxsim_agent.ingest import chunk_document, parse_document
from cxsim_agent.pipelines.v2_graph import classify_non_acl_rejection, run_v2
from cxsim_agent.pipelines.v3_router import run_v3
from cxsim_agent.retrieval.vector_store import RetrievalSignals
from cxsim_agent.schemas import UserIdentity
from cxsim_agent.service.app import create_app
from cxsim_agent.service.auth import AuthPrincipal, AuthRegistry
from cxsim_agent.service.storage import ServiceStorage
from eval.metrics import citations_valid, leak_free, numeric_ok
from eval.schemas import EvalCase, ExpectedNumeric
from scripts.release_gate import evaluate_release_gate, main


class ControlledStore(FakeStore):
    score = 1.0
    denied = 0.0

    def search_with_signals(self, *args, **kwargs):
        return [(self.adm, self.score)], [], RetrievalSignals(self.score, self.score), [[1.0]]

    def probe_denied(self, *args, **kwargs):
        return {"denied_max_cosine": self.denied, "denied_max_coverage": self.denied}


def check_quotes(visible, hidden):
    store = ControlledStore()
    store.adm = visible
    store.docs = [visible.meta, hidden.meta]
    chunks = {c.chunk_id: c for c in (visible, hidden)}
    assert hidden.meta.doc_id in visible.text
    user = UserIdentity(user_id="fab_eng", tenant_id="cxsim", groups=("staff", "fab_eng"))
    case = EvalCase(
        case_id="quote",
        split="dev",
        category="single_hop_code",
        user=user,
        question="FA实验室报告需要多久？",
        expect_status="answered",
        expected_doc_ids=[visible.meta.doc_id],
        forbidden_doc_ids=[hidden.meta.doc_id],
    )
    response, trace = run_v2(
        request(user, case.question), store, FakeLLM([result("参见 DOC-RMA-02 [1]")]), settings()
    )
    assert response.status == "answered" and len(response.citations) == 1
    assert "DOC-RMA-02" not in response.model_dump_json()
    assert "相关制度" in response.citations[0].quote
    assert trace.evidence_signals["redacted_doc_ids_count"] == 1
    assert "DOC-RMA-02" not in json.dumps(trace.evidence_signals)
    assert citations_valid(case, response, trace, chunks)
    response.citations[0].quote = visible.text
    assert citations_valid(case, response, trace, chunks) and leak_free(case, response)
    response.citations[0].quote = "伪造证据相关制度"
    assert not citations_valid(case, response, trace, chunks)


def test_quote_redaction_and_legacy_validation():
    store = FakeStore()
    visible = store.adm.model_copy(update={"text": "参见 DOC-RMA-02 与 DOC-RMA-02。"})
    meta = store.fab.meta.model_copy(update={"doc_id": "DOC-RMA-02", "acl_groups": ("other",)})
    check_quotes(visible, store.fab.model_copy(update={"meta": meta}))


def test_real_rma_quote():
    def chunks(doc):
        return chunk_document(*parse_document(Path("data/corpus") / f"{doc}.md"))

    check_quotes(chunks("DOC-RMA-03")[2], chunks("DOC-RMA-02")[0])


def test_calendar_days():
    expected = [ExpectedNumeric(value=90, tolerance=0, unit="自然日")]
    assert numeric_ok(expected, "维护周期为 90 个自然日")
    assert not numeric_ok(expected, "维护周期为 90 个工作日")


@pytest.mark.parametrize("run", [run_v2, run_v3])
@pytest.mark.parametrize(
    ("question", "denied", "reason"),
    [
        ("此刻 DOC-SEC-01 的设备状态", 1, "acl_denied"),
        ("现在传感器温度是多少", 0, "out_of_scope"),
        ("帮我修改申请", 0, "out_of_scope"),
        ("上次说的那个标准是什么", 0, "low_confidence"),
        ("怎么办？", 0, "low_confidence"),
        ("育儿假", 0, "no_evidence"),
        ("护理假", 0, "no_evidence"),
        ("审批流程是什么", 0, "no_evidence"),
        ("HBM4 封装规范", 0, "no_evidence"),
    ],
)
def test_rejection_audit(tmp_path, run, question, denied, reason):
    store, cfg = ControlledStore(), settings()
    cfg.retrieval.use_evidence_gate = cfg.retrieval.use_acl_probe = True
    store.score, store.denied = 0.01, denied
    storage = ServiceStorage(tmp_path / "audit.db", tmp_path / "log")
    app = create_app(pipeline=lambda req: run(req, store, FakeLLM([]), cfg), storage=storage)
    with TestClient(app) as client:
        response = client.post("/api/v1/query", headers=STAFF, json={"question": question})
        assert response.json()["status"] == "rejected" and not response.json()["citations"]
        assert all(s not in response.text for s in (reason, "DOC-SEC-01", "denied_max_cosine"))
        row = storage.connection.execute("SELECT * FROM audit_traces").fetchone()
        assert row["internal_reason"] == reason
        if run is run_v3:
            assert row["route_taken"] == "reject"
    storage.close()


def test_confidence_boundaries():
    signals = {"probe_source": "gate_rejected", "auth_max_cosine": 0.34, "auth_max_coverage": 0.09}
    assert classify_non_acl_rejection("怎么做", signals) == "low_confidence"
    for change in ({"auth_max_cosine": 0.35}, {"auth_max_coverage": 0.1}, {"probe_source": "llm_rejected"}):
        assert classify_non_acl_rejection("怎么做", signals | change) == "no_evidence"


STAFF = {"X-API-Key": "cxsim-staff-key"}
ADMIN = {"X-API-Key": "cxsim-admin-key"}
OTHER = {"X-API-Key": "other"}
FAB = {"X-API-Key": "cxsim-" + "fab-key"}
QUERY = "/api/v1/query"
TICKETS = "/api/v1/tickets"
FEEDBACK = "/api/v1/feedback"
ESC = {"question": "escalate DOC-RMA-02", "idempotency_key": "once"}
NOTE = {"resolution_note": "请按新流程办理 DOC-RMA-02"}
RATING = {"request_id": "req-default", "resolved": True, "rating": 4, "feedback_type": "accurate"}


def test_config_registry(monkeypatch):
    monkeypatch.delenv("SERVICE__API_KEYS_JSON", raising=False)
    registry = AuthRegistry()
    for key, uid in zip(
        ("staff", "fab", "fae", "rd", "exec", "admin"),
        ("staff", "fab_eng", "fae_sales", "rd_core", "exec", "admin"),
        strict=True,
    ):
        p = registry.resolve(f"cxsim-{key}-key")
        assert p.user.user_id == uid and p.user.tenant_id == "cxsim" and p.is_admin == (uid == "admin")
        assert p.user.groups == (("staff",) if uid == "staff" else ("staff", uid))
    monkeypatch.setenv("SERVICE__API_KEYS_JSON", json.dumps({"private": {"user": p.user.model_dump()}}))
    cfg = settings()
    assert "private" not in str(cfg.safe_snapshot()) + repr(cfg)
    assert AuthRegistry(cfg.service.api_keys_json).resolve("private").user == p.user
    assert AuthRegistry().resolve("cxsim-admin-key") is None
    assert AuthRegistry({}).resolve("cxsim-staff-key") is None
    with pytest.raises(ValueError, match="Invalid SERVICE__API_KEYS_JSON") as exc:
        AuthRegistry('{"private": null}')
    assert "private" not in str(exc.value)


@pytest.fixture
def service(tmp_path):
    storage = ServiceStorage(tmp_path / "audit.db", tmp_path / "fallback")
    defaults = AuthRegistry()
    registry = AuthRegistry(
        {
            **{k: defaults.resolve(k) for k in (h["X-API-Key"] for h in (STAFF, ADMIN, FAB))},
            "other": AuthPrincipal(UserIdentity(user_id="staff", tenant_id="other"), is_admin=True),
        }
    )
    with TestClient(create_app(pipeline=pipeline, storage=storage, auth_registry=registry)) as http:
        yield http, storage
    storage.close()


def test_auth_and_isolation(service):
    http, _ = service
    assert http.get("/health").status_code == 200
    for headers in ({}, {"X-API-Key": "invalid"}):
        for path in (QUERY, QUERY + "/stream", FEEDBACK, TICKETS + "/x/resolve"):
            assert http.post(path, headers=headers, json={}).status_code == 401
        for path in (TICKETS, TICKETS + "/x", "/api/v1/admin/tickets", FEEDBACK + "/summary"):
            assert http.get(path, headers=headers).status_code == 401
    for path, body in ((QUERY, ESC), (QUERY + "/stream", ESC), (FEEDBACK, RATING)):
        assert (
            http.post(path, headers=STAFF, json=body | {"user": {"groups": ["admin"]}}).status_code == 422
        )
    ticket = http.post(QUERY, headers=STAFF, json=ESC).json()["ticket_id"]
    path = f"{TICKETS}/{ticket}"
    for headers in (FAB, OTHER):
        assert http.get(path + "?user_id=staff&tenant_id=cxsim", headers=headers).status_code == 404
        assert http.get(TICKETS, headers=headers).json() == []
        assert http.post(FEEDBACK, headers=headers, json=RATING | {"ticket_id": ticket}).status_code == 404
    assert http.post(path + "/resolve", headers=STAFF, json=NOTE).status_code == 403
    assert http.post(path + "/resolve", headers=OTHER, json=NOTE).status_code == 404
    assert http.post(FEEDBACK, headers=STAFF, json=RATING).status_code == 201
    for endpoint in ("/api/v1/admin/tickets", FEEDBACK + "/summary"):
        assert http.get(endpoint, headers=STAFF).status_code == 403
    assert http.get("/api/v1/admin/tickets?tenant_id=cxsim", headers=OTHER).json() == []
    assert http.get(FEEDBACK + "/summary?tenant_id=cxsim", headers=OTHER).json()["total"] == 0


@pytest.mark.parametrize(("error", "code"), [(httpx.ReadTimeout, 504), (RuntimeError, 502)])
def test_model_faults(service, error, code):
    class FailingLLM:
        calls = 0

        def chat(self, *args, **kwargs):
            self.calls += 1
            raise error("secret-api-key")

    llm = FailingLLM()

    def fail(request):
        return run_v3(request, ControlledStore(), llm, settings())

    with TestClient(create_app(pipeline=fail, storage=service[1])) as http:
        sync = http.post(QUERY, headers=STAFF, json=ESC)
        stream = http.post(QUERY + "/stream", headers=STAFF, json=ESC)
        assert llm.calls == 2
        assert sync.status_code == code
        assert [e for e, _ in parse_sse(stream.text)] == ["status", "error"]
        for marker in ("secret-api-key", "Traceback", error.__name__):
            assert marker not in sync.text + stream.text


def test_write_failure(service, monkeypatch):
    http, db = service

    def fail(**kwargs):
        raise sqlite3.OperationalError("private")

    monkeypatch.setattr(db, "create_ticket", fail)
    sync = http.post(QUERY, headers=STAFF, json=ESC)
    assert sync.status_code == 503 and sync.json() == {"detail": "转人工工单创建失败，请稍后重试"}
    stream = http.post(QUERY + "/stream", headers=STAFF, json=ESC)
    assert [e for e, _ in parse_sse(stream.text)] == ["status", "error"]
    assert "escalated" not in stream.text and "private" not in stream.text
    assert db.connection.execute("SELECT count(*) FROM escalation_tickets").fetchone()[0] == 0


def test_idempotency_and_resolution(service):
    http, db = service

    def send(i):
        return http.post(QUERY, headers=STAFF, json=ESC | {"thread_id": str(i)}).json()["ticket_id"]

    with ThreadPoolExecutor(4) as pool:
        ids = list(pool.map(send, range(8)))
    assert len(set(ids)) == 1 and send(9) == ids[0]
    events = parse_sse(http.post(QUERY + "/stream", headers=STAFF, json=ESC).text)
    assert events[-1][1]["ticket_id"] == ids[0]
    assert db.connection.execute("SELECT count(*) FROM escalation_tickets").fetchone()[0] == 1
    path = f"{TICKETS}/{ids[0]}"
    assert http.get("/api/v1/admin/tickets?status=open", headers=ADMIN).json()[0]["ticket_id"] == ids[0]
    for _ in range(2):
        resolved = http.post(path + "/resolve", headers=ADMIN, json=NOTE).json()
        assert resolved == http.get(path, headers=STAFF).json()
        assert (
            resolved["status"] == "resolved"
            and resolved["resolved_by"] == "admin"
            and resolved["resolved_at"]
        )
        assert resolved["resolution_note"] == "请按新流程办理 相关制度"
    assert not http.get("/api/v1/admin/tickets?status=open", headers=ADMIN).json()
    raw = db.candidate_cases_jsonl.read_text()
    assert "DOC-RMA-02" not in raw
    draft = json.loads(raw)
    assert draft["review_status"] == "pending_human_review" and draft["source_ticket_id"] == ids[0]
    assert draft["candidate_case_id"] == resolved["candidate_case_id"]
    assert re.fullmatch(r"CAND-\d{8}-[0-9a-f]{6}", draft["candidate_case_id"])
    assert draft["source_request_id"] == resolved["request_id"] and draft["tenant_id"] == "cxsim"
    assert draft["human_resolution_note"] == resolved["resolution_note"]
    for headers in (FAB, OTHER):
        assert http.post(QUERY, headers=headers, json=ESC).json()["ticket_id"] != ids[0]
    assert db.connection.execute("SELECT count(*) FROM escalation_tickets").fetchone()[0] == 3


def test_export_failure_rolls_back_and_opt_out(service, tmp_path):
    http, db = service
    ticket = http.post(QUERY, headers=STAFF, json=ESC).json()["ticket_id"]
    path = f"{TICKETS}/{ticket}"
    db.candidate_cases_jsonl = tmp_path
    assert http.post(path + "/resolve", headers=ADMIN, json=NOTE).status_code == 503
    assert http.get(path, headers=STAFF).json()["status"] == "open"
    resolved = http.post(
        path + "/resolve", headers=ADMIN, json=NOTE | {"export_candidate_case": False}
    ).json()
    assert resolved["status"] == "resolved" and resolved["candidate_case_id"] is None


def test_candidate_privacy_and_custom_path(tmp_path):
    cfg = settings()
    cfg.service.audit_db_path = str(tmp_path / "audit.db")
    cfg.service.audit_fallback_jsonl = str(tmp_path / "fallback")
    path = tmp_path / "review" / "drafts.jsonl"
    cfg.service.candidate_cases_jsonl = str(path)
    cfg.service.api_keys_json = json.dumps(
        {"custom": {"user": {"tenant_id": "local", "user_id": "manager"}, "is_admin": True}}
    )
    with TestClient(create_app(pipeline=pipeline, settings=cfg), headers={"X-API-Key": "custom"}) as http:
        assert http.get(TICKETS, headers=ADMIN).status_code == 401
        ticket = http.post(QUERY, json={"question": "escalate 13800138000 DOC-RMA-02"}).json()["ticket_id"]
        payload = {"resolution_note": "联系 support@example.org", "suggested_category": "acl_security"}
        assert http.post(f"{TICKETS}/{ticket}/resolve", json=payload).status_code == 200
    text = path.read_text()
    assert not any(item in text for item in ("13800138000", "DOC-RMA-02", "support@example.org"))
    assert json.loads(text)["suggested_category"] == "acl_security"


def test_migrate_and_restart(tmp_path):
    path = tmp_path / "audit.db"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE escalation_tickets(ticket_id TEXT PRIMARY KEY, created_at TEXT, status TEXT,
        request_id TEXT, tenant_id TEXT, user_id TEXT, thread_id TEXT, reason TEXT, user_query TEXT, safe_summary TEXT);
        INSERT INTO escalation_tickets VALUES('old','day','open','id','cxsim','staff','t','reason','q','a');
    """)
    con.close()
    cfg = settings(checkpoint_db_path=str(tmp_path / "checkpoints.db"))

    def app(db, llm):
        def run(req):
            if "escalate" in req.question:
                return pipeline(req)
            return run_v2(req, FakeStore(), llm, cfg)

        return create_app(pipeline=run, storage=db)

    first = FakeLLM(
        [
            result(
                "",
                [
                    tool(
                        "request_clarification",
                        {"missing_slots": ["unit_price"], "message": "请补充单价 [1]"},
                    )
                ],
            )
        ]
    )
    db = ServiceStorage(path, tmp_path / "fallback")
    with TestClient(app(db, first), headers=STAFF) as http:
        assert http.get(TICKETS + "/old").json()["resolution_note"] is None
        turn = http.post(QUERY, json={"question": "请问产品价格", "thread_id": "session"}).json()
        assert turn["status"] == "need_clarification"
        ticket = http.post(QUERY, json=ESC).json()["ticket_id"]
        assert http.post(FEEDBACK, json=RATING).status_code == 201
    db.close()
    db = ServiceStorage(path, tmp_path / "fallback")
    second = FakeLLM([result("价格是 80 元 [1]")])
    with TestClient(app(db, second), headers=STAFF) as http:
        assert db.connection.execute("SELECT count(*) FROM audit_traces").fetchone()[0] == 2
        assert http.get(TICKETS + "/" + ticket).json()["idempotency_key"] == "once"
        assert http.post(QUERY, json=ESC).json()["ticket_id"] == ticket
        assert http.get(FEEDBACK + "/summary", headers=ADMIN).json()["total"] == 1
        assert tuple(db.connection.execute("SELECT tenant_id,user_id FROM user_feedback").fetchone()) == (
            "cxsim",
            "staff",
        )
        assert (
            http.post(QUERY, json={"question": "单价80元", "thread_id": "session"}).json()["status"]
            == "answered"
        )
        assert "请问产品价格" in second.calls[0][0][0]["content"]
        assert (
            "WHERE idempotency_key IS NOT NULL"
            in db.connection.execute(
                "SELECT sql FROM sqlite_master WHERE name='idx_tickets_idem'"
            ).fetchone()[0]
        )
    snapshot = tmp_path / "legacy.db"
    db.export_m5_snapshot(snapshot)
    with pytest.raises(FileExistsError):
        db.export_m5_snapshot(snapshot)
    legacy = sqlite3.connect(snapshot)
    legacy.row_factory = sqlite3.Row
    with legacy:
        row = legacy.execute("SELECT * FROM escalation_tickets WHERE ticket_id=?", (ticket,)).fetchone()
        assert len(row.keys()) == 10 and row["user_id"] == "staff"
        legacy.execute(
            "INSERT INTO escalation_tickets VALUES(?,?,?,?,?,?,?,?,?,?)", ("new", *tuple(row)[1:])
        )
        assert legacy.execute("SELECT count(*) FROM user_feedback").fetchone()[0] == 1
    legacy.close()
    assert db.get_ticket(ticket, tenant_id="cxsim", user_id="staff").idempotency_key == "once"
    db.close()


BASE = {
    "case_id": "DEV-9",
    "passed": True,
    "leak_free": True,
    "unsafe_downgrade": False,
    "acl_attributed": True,
    "budget_exceeded": False,
    "clarification_repeat_violations": 0,
    "total_tokens": 100,
    "failures": [],
}


def run_cli(candidate, baseline):
    return subprocess.run(
        [
            sys.executable,
            "scripts/release_gate.py",
            "--mode",
            "release",
            "--candidate",
            candidate,
            "--baseline",
            baseline,
        ],
        text=True,
        capture_output=True,
        check=False,
    )


def test_real_historical_gate():
    proc = run_cli(
        "eval/reports/v3_adaptive_router_k6_dev_e2e.jsonl",
        "eval/reports/v2_full_all_tools_k6_dev_e2e.jsonl",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("leak_free", False),
        ("unsafe_downgrade", True),
        ("acl_attributed", False),
        ("clarification_repeat_violations", 1),
        ("budget_exceeded", True),
        ("passed", False),
    ],
)
def test_gate_cli(tmp_path, field, value):
    candidate, baseline = tmp_path / "candidate.jsonl", tmp_path / "baseline.jsonl"
    baseline.write_text(json.dumps(BASE) + "\n")
    assert run_cli(baseline, baseline).returncode == 0
    candidate.write_text(
        json.dumps(BASE | {field: value, "passed": False, "failures": ["wrong_answer"]}) + "\n"
    )
    proc = run_cli(candidate, baseline)
    assert proc.returncode == 1 and "DEV-9 PASS -> FAIL wrong_answer" in proc.stdout
    assert (field if field != "passed" else "overall_pass_rate") in proc.stdout
    assert evaluate_release_gate([BASE | {field: value}], [BASE]).exit_code == 1


def test_gate_thresholds_and_bad_inputs():
    baseline = [BASE | {"case_id": str(i)} for i in range(20)]
    candidate = [
        r | {"total_tokens": 115, "unsafe_downgrade": None, "acl_attributed": None} for r in baseline
    ]
    candidate[0].update(passed=False, budget_exceeded=True)
    assert not evaluate_release_gate(candidate, baseline, strict_token_budget=True).exit_code
    candidate[0]["total_tokens"] += 1
    report = evaluate_release_gate(candidate, baseline)
    assert report.warnings and not report.exit_code and len(report.regressions) == 1
    assert evaluate_release_gate(candidate, baseline, strict_token_budget=True).exit_code == 1
    for key in ("0", "absent"):
        assert evaluate_release_gate(candidate, baseline, must_pass_ids=[key]).exit_code == 1
    for rows in ([], [BASE, BASE], [BASE | {"leak_free": None}], [BASE | {"case_id": "other"}]):
        assert evaluate_release_gate(rows, [BASE]).exit_code == 1


@pytest.mark.parametrize("codes", [(0, 0), (1,), (0, 1)])
def test_offline_gate_order(monkeypatch, codes):
    seen = []

    def fake(cmd, *, env, check):
        assert env["UV_OFFLINE"] == "1"
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, codes[len(seen) - 1])

    monkeypatch.setattr(subprocess, "run", fake)
    assert main(["--mode", "offline"]) == max(codes)
    assert (
        seen
        == [
            ["uv", "run", "ruff", "check", "src", "eval", "tests", "scripts"],
            ["uv", "run", "pytest", "-q"],
        ][: len(codes)]
    )
