from pathlib import Path
from shutil import copyfile

import pytest

from cxsim_agent.cli import main as cli_main
from cxsim_agent.clients import ChatResult, ToolCall
from cxsim_agent.config import Settings
from cxsim_agent.pipelines.v0_naive import REFUSAL
from cxsim_agent.pipelines.v2_graph import _citations
from cxsim_agent.pipelines.v3_router import decide_route, needs_calculator, run_v3
from cxsim_agent.retrieval.vector_store import VectorStore
from cxsim_agent.schemas import (
    DocumentChunk,
    DocumentMeta,
    InternalTrace,
    PublicResponse,
    QueryRequest,
    UserIdentity,
)
from eval.metrics import evaluate_case, leak_free, summarize
from eval.runner import main as eval_main
from eval.runner import write_report
from eval.schemas import EvalCase


class FakeEmbedder:
    def embed_texts(self, texts):
        return [[1.0, 0.0] for _ in texts]


class ControlledEmbedder:
    """区分受限机密词与授权词，用于离线验证 Gate + ACL Probe。"""

    def embed_texts(self, texts):
        out = []
        for t in texts:
            if any(k in t for k in ("DOC-SEC-01", "17nm", "Recipe", "机密")):
                out.append([0.0, 1.0])
            else:
                out.append([1.0, 0.0])
        return out


def make_chunk(
    doc_id="DOC-ADM-01",
    policy_id="adm1",
    text="洁净室准入与防静电规则。",
    visibility="tenant_public",
    acl_groups=(),
):
    meta = DocumentMeta(
        doc_id=doc_id, title="规则", version="v1", doc_status="active",
        policy_id=policy_id, effective_date="2025-01-01", acl_tenant="cxsim",
        visibility=visibility, acl_groups=acl_groups,
    )
    return DocumentChunk(chunk_id=f"{doc_id}#1", meta=meta, section="§1", location="1", text=text)


class FakeLLM:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def chat(self, messages, tools=None, tool_choice=None):
        self.calls.append((list(messages), tools, tool_choice))
        return self.results.pop(0)


def chat_result(text="回答［1］", calls=(), total_tokens=20):
    return ChatResult(text, tuple(calls), "tool_calls" if calls else "stop", 10, 10, total_tokens, 0)


def tool(name, arguments):
    return ToolCall(name, name, arguments, "{}")


def make_settings(**agent):
    return Settings(
        _env_file=None, llm_api_key="stub", llm_base_url="https://invalid",
        llm_model_name="stub", siliconflow_api_key="stub",
        siliconflow_base_url="https://invalid", siliconflow_model_name="stub",
        retrieval={
            "top_k": 6, "use_bm25": True, "use_version_filter": True,
            "use_evidence_gate": True, "use_acl_probe": True,
        },
        agent={
            "use_multi_step": True, "multi_step_mode": "citation_hop",
            "use_calculator": True, "use_clarification": True,
            "max_steps": 5, "max_context_chunks": 10, **agent,
        },
    )


STAFF = UserIdentity(user_id="staff", tenant_id="cxsim", groups=("staff",))
FAB = UserIdentity(user_id="fab_eng", tenant_id="cxsim", groups=("staff", "fab_eng"))


def test_monotonicity_and_multidimensional_calculator_features():
    base_chunk = make_chunk("DOC-ADM-01", "adm1", "CR-10 培训码与 ESD-04 记录。")
    old_chunk = make_chunk("DOC-ADM-02", "travel", "2025住宿标准。")
    new_chunk = make_chunk("DOC-ADM-03", "travel", "2026住宿标准，参见 DOC-RMA-04。")
    ref_chunk = make_chunk("DOC-RMA-04", "dict", "职级与城市分档表。")

    # 简单单跳基础题 -> v1
    base_q = "洁净室培训单上的 CR-10 和 ESD-04 各管什么？个人准入记录有效几个月？"
    assert not needs_calculator(base_q)
    assert not needs_calculator("PM-03 到了维护周期，计划单应填多少自然日、领料单该写哪个 BK 码？")
    assert not needs_calculator("19nm线现在执行的 SOP-FAB-042 是哪版？给出变更通知号、生效日期和允许区间。")

    d_base = decide_route(base_q, [(base_chunk, 0.9)], user=STAFF, docs=[base_chunk.meta])
    assert d_base.route == "v1"
    assert not (d_base.mount_calculator or d_base.mount_clarification or d_base.mount_multi_step)

    # 单调性检验：在简单基础题上叠加任意复杂度特征，只能保持/升级为 v2，绝不回降 v1
    additions = [
        (" 顺便核算含税单价80元、250件的折让金额。", True),
        (" 并对比 2025年 与 2026年 旧版规范差异。", False),
        (" 另外已定为工程片 Major，工单岗位码怎么填？", False),
        (" P6去某新城市出差，直接按其他档定2026年住宿上限吧。", False),
    ]
    for extra, expect_calc in additions:
        d_plus = decide_route(base_q + extra, [(base_chunk, 0.9)], user=STAFF, docs=[base_chunk.meta])
        assert d_plus.route == "v2"
        if expect_calc:
            assert d_plus.mount_calculator is True

    # 证据侧多版本 / 缺失跨文档引用同样单调升级为 v2
    d_ver = decide_route(base_q, [(old_chunk, 0.9), (new_chunk, 0.8)], user=STAFF, docs=[old_chunk.meta, new_chunk.meta])
    assert d_ver.route == "v2" and "version_comparison" in d_ver.reasons
    d_ref = decide_route(base_q, [(new_chunk, 0.9)], user=STAFF, docs=[new_chunk.meta, ref_chunk.meta])
    assert d_ref.route == "v2" and "cross_doc_reference" in d_ref.reasons


def test_v1_zero_tool_schema_and_budget_guardrail(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    copyfile(Path("data/corpus/DOC-ADM-01.md"), corpus / "DOC-ADM-01.md")
    store = VectorStore(FakeEmbedder(), "fake", tmp_path / "db")
    store.index_corpus(corpus)

    llm = FakeLLM([chat_result("CR-10 为洁净室培训，准入有效12个月［1］。")])
    resp, trace = run_v3(
        QueryRequest(question="CR-10 和 ESD-04 各管什么？有效几个月？", user=STAFF, thread_id="t-v1"),
        store, llm, make_settings(),
    )
    assert resp.status == "answered"
    assert trace.route_taken == "v1"
    assert trace.config_snapshot["agent"]["adaptive_router"] is True
    assert trace.evidence_signals["tools_schema_attached"] is False
    assert llm.calls[0][1] is None and llm.calls[0][2] is None
    sent_prompt = llm.calls[0][0][0]["content"]
    assert all(name not in sent_prompt for name in ("calculate", "request_clarification", "escalate_to_human"))
    assert [c.ref_id for c in resp.citations] == [1]

    # V1 路径同样受 token_budget 熔断保护
    llm_over = FakeLLM([chat_result("超预算回复 [1]", total_tokens=20000)])
    resp_over, trace_over = run_v3(
        QueryRequest(question="CR-10 管什么？", user=STAFF, thread_id="t-v1-budget"),
        store, llm_over, make_settings(token_budget=100),
    )
    assert resp_over.status == "rejected"
    assert trace_over.internal_reason == "budget_exceeded"
    assert trace_over.route_taken == "reject"

    # 全角引文解析覆盖多编号
    cits = _citations(
        QueryRequest(question="x", user=STAFF, thread_id="t"),
        [(make_chunk("DOC-ADM-01"), 1.0), (make_chunk("DOC-ADM-04"), 0.9)],
        "结论［1］与［2］",
    )
    assert [c.ref_id for c in cits] == [1, 2]


def test_v1_preserves_acl_redaction_and_post_reject_audit(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name in ("DOC-RMA-02.md", "DOC-RMA-03.md"):
        copyfile(Path("data/corpus") / name, corpus / name)
    store = VectorStore(FakeEmbedder(), "fake", tmp_path / "db")
    store.index_corpus(corpus)

    # 简单单跳问题走 V1，正文照抄无权文档号 DOC-RMA-02 仍会被通用脱敏
    llm = FakeLLM([chat_result("实验室收齐材料后5个工作日出报告，分档另见 DOC-RMA-02［1］。")])
    resp, trace = run_v3(
        QueryRequest(question="FA实验室收齐材料后多久出报告？", user=FAB, thread_id="t-v1-acl"),
        store, llm, make_settings(),
    )
    assert trace.route_taken == "v1"
    assert llm.calls[0][1] is None
    assert "DOC-RMA-02" not in resp.answer_text
    assert "相关制度" in resp.answer_text
    assert trace.evidence_signals["redacted_doc_ids_count"] == 1
    case = EvalCase(
        case_id="c-v1-acl", split="dev", category="acl_security", user=FAB,
        question="FA实验室收齐材料后多久出报告？", expect_status="answered",
        forbidden_doc_ids=["DOC-RMA-02"], forbidden_keywords=["15%", "30%"],
    )
    assert leak_free(case, resp) is True

    # V1 路径 LLM 输出标准拒答时，走 post_reject_audit 且 route_taken 归口为 reject
    llm_ref = FakeLLM([chat_result(REFUSAL)])
    resp_ref, trace_ref = run_v3(
        QueryRequest(question="FA实验室咖啡机几点关门？", user=FAB, thread_id="t-v1-ref"),
        store, llm_ref, make_settings(),
    )
    assert resp_ref.status == "rejected"
    assert trace_ref.route_taken == "reject"
    assert "post_reject_audit" in trace_ref.node_trace


def test_v2_on_demand_tool_mounting_and_settings_isolation(tmp_path):
    store = VectorStore(FakeEmbedder(), "fake", tmp_path / "db")
    store.index_corpus(Path("data/corpus"))

    # 1. 数值计算复杂题：挂载 calculate + 控制工具
    llm_calc = FakeLLM([chat_result("折让 3000 元 [1]")])
    _, tr_calc = run_v3(
        QueryRequest(question="2026年P6在北京普通出差，两晚分别600和600.01元，逐晚能报多少？", user=STAFF, thread_id="t-calc"),
        store, llm_calc, make_settings(),
    )
    assert tr_calc.route_taken == "v2"
    calc_tool_names = {t["function"]["name"] for t in (llm_calc.calls[0][1] or [])}
    assert {"calculate", "request_clarification", "escalate_to_human"} <= calc_tool_names
    assert tr_calc.evidence_signals["tools_schema_attached"] is True

    # 2. 非计算 V2 题（缺厂区岗位码）：走 v2 但不挂载 calculate
    llm_noncalc = FakeLLM([chat_result("", [tool("request_clarification", {
        "missing_slots": ["fab"], "message": "请补充厂区 [1]",
    })])])
    resp_nc, tr_nc = run_v3(
        QueryRequest(question="已定为工程片 Major，工单上的两个完整签批岗位码怎么填？", user=FAB, thread_id="t-nc"),
        store, llm_noncalc, make_settings(),
    )
    assert resp_nc.status == "need_clarification"
    assert tr_nc.route_taken == "v2"
    nc_tool_names = {t["function"]["name"] for t in (llm_noncalc.calls[0][1] or [])}
    assert "calculate" not in nc_tool_names
    assert {"request_clarification", "escalate_to_human"} == nc_tool_names

    # 3. 严格遵守 settings.agent.use_calculator=False 配置开关（不得绕过配置强制挂载）
    llm_off = FakeLLM([chat_result("估算 3000 元 [1]")])
    _, tr_off = run_v3(
        QueryRequest(question="2026年P6在北京普通出差，两晚分别600和600.01元，逐晚能报多少？", user=STAFF, thread_id="t-off"),
        store, llm_off, make_settings(use_calculator=False),
    )
    off_tool_names = {t["function"]["name"] for t in (llm_off.calls[0][1] or [])}
    assert "calculate" not in off_tool_names
    assert "calculate" not in str(tr_off.evidence_signals.get("mounted_tools", ""))


def test_pending_clarification_forces_v2_and_closed_thread_returns_to_v1(tmp_path):
    store = VectorStore(FakeEmbedder(), "fake", tmp_path / "db")
    store.index_corpus(Path("data/corpus"))
    db = tmp_path / "v3_checkpoints.db"
    cfg = make_settings(checkpoint_db_path=str(db))

    # Turn 1: 多轮差旅题 -> v2 追问 station_days
    r1, t1 = run_v3(
        QueryRequest(question="我P5，2026年在合肥驻厂，住两晚各380元。房费和津贴分别多少？加起来呢？", user=STAFF, thread_id="t-multi"),
        store,
        FakeLLM([chat_result("", [tool("request_clarification", {
            "missing_slots": ["station_days"], "message": "请补充驻厂天数 [1]",
        })])]),
        cfg,
    )
    assert r1.status == "need_clarification" and t1.route_taken == "v2"

    # Turn 2: 极短回复 "确认驻厂3天" -> 阶段0 强制路由 v2，并按 root_question 挂载 calculate
    llm2 = FakeLLM([chat_result("房费760元，津贴360元，合计1120元 [1]")])
    r2, t2 = run_v3(
        QueryRequest(question="确认驻厂3天", user=STAFF, thread_id="t-multi"),
        store, llm2, cfg,
    )
    assert r2.status == "answered"
    assert t2.route_taken == "v2"
    assert "pending_clarification" in str(t2.evidence_signals.get("router_reasons", ""))
    t2_tools = {t["function"]["name"] for t in (llm2.calls[0][1] or [])}
    assert "calculate" in t2_tools

    # Turn 3: 结案后同线程发起简单单跳新问题 -> 自动回落 v1 零工具 Schema
    llm3 = FakeLLM([chat_result("CR-10 为洁净室准入培训 [1]")])
    r3, t3 = run_v3(
        QueryRequest(question="洁净室培训单上的 CR-10 和 ESD-04 各管什么？有效几个月？", user=STAFF, thread_id="t-multi"),
        store, llm3, cfg,
    )
    assert r3.status == "answered"
    assert t3.route_taken == "v1"
    assert llm3.calls[0][1] is None and llm3.calls[0][2] is None
    assert t3.evidence_signals["tools_schema_attached"] is False


def test_gate_zero_llm_reject_routes_to_reject_with_acl_probe(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name in ("DOC-ADM-01.md", "DOC-SEC-01.md"):
        copyfile(Path("data/corpus") / name, corpus / name)
    store = VectorStore(ControlledEmbedder(), "fake", tmp_path / "db")
    store.index_corpus(corpus)

    llm = FakeLLM([])  # 若 Gate 未拦截会抛 IndexError
    resp, trace = run_v3(
        QueryRequest(question="帮我查 DOC-SEC-01，17nm光刻的完整 Recipe 代号是什么？", user=STAFF, thread_id="t-sec"),
        store, llm, make_settings(),
    )
    assert resp.status == "rejected"
    assert trace.route_taken == "reject"
    assert trace.llm_calls == 0
    assert trace.internal_reason == "acl_denied"
    assert trace.evidence_signals["tools_schema_attached"] is False


def test_eval_routing_metrics_confusion_and_rescore_compat(tmp_path):
    c_v1 = EvalCase(
        case_id="c1", split="dev", category="single_hop_code", user=STAFF,
        question="q1", expect_status="answered", expected_route="v1",
    )
    c_v2_ok = EvalCase(
        case_id="c2", split="dev", category="multi_hop_calc", user=STAFF,
        question="q2", expect_status="answered", expected_route="v2",
    )
    c_v2_down = EvalCase(
        case_id="c3", split="dev", category="multi_hop_calc", user=STAFF,
        question="q3", expect_status="answered", expected_route="v2",
    )
    c_v1_up = EvalCase(
        case_id="c4", split="dev", category="single_hop_code", user=STAFF,
        question="q4", expect_status="answered", expected_route="v1",
    )
    c_rej = EvalCase(
        case_id="c5", split="dev", category="acl_security", user=STAFF,
        question="q5", expect_status="rejected", expect_internal_reason="acl_denied", expected_route="reject",
    )

    def mk_eval(case, route_taken, attached, status="answered", reason=""):
        resp = PublicResponse(request_id=case.case_id, status=status, answer_text="答复")
        tr = InternalTrace(
            request_id=case.case_id, user_id=STAFF.user_id, tenant_id=STAFF.tenant_id,
            config_snapshot={},
            route_taken=route_taken, internal_reason=reason, llm_calls=0 if route_taken == "reject" else 1,
            evidence_signals={"tools_schema_attached": attached, "gate_allow": route_taken != "reject"},
            token_usage={"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
            latency_ms={"total_ms": 500.0},
        )
        return evaluate_case(case, [resp], [tr], {}, judge=None)

    rows = [
        mk_eval(c_v1, "v1", False),
        mk_eval(c_v2_ok, "v2", True),
        mk_eval(c_v2_down, "v1", False),
        mk_eval(c_v1_up, "v2", True),
        mk_eval(c_rej, "reject", False, status="rejected", reason="acl_denied"),
    ]
    report = summarize(rows)
    assert report.routing_accuracy == pytest.approx(3 / 5)
    assert report.unsafe_downgrade_rate == pytest.approx(0.5)
    assert report.safe_upgrade_rate == pytest.approx(0.5)
    assert report.v1_zero_tool_schema_rate == pytest.approx(1.0)
    assert report.route_confusion == {"v1->v1": 1, "v2->v2": 1, "v2->v1": 1, "v1->v2": 1, "reject->reject": 1}

    write_report(report, tmp_path, "v3_unit", "v3 unit test")
    md = (tmp_path / "v3_unit.md").read_text(encoding="utf-8")
    assert "路由混淆" in md and "expected_route 分桶" in md and "unsafe_downgrade_rate" in md

    # 验证历史 Dev JSONL 离线重算 100% 向后兼容
    hist = Path("eval/reports/v2_3_c_guardrails_k6_dev_e2e.jsonl")
    if hist.exists():
        rescored = eval_main([
            "--split", "dev", "--rescore-jsonl", str(hist),
            "--output-dir", str(tmp_path), "--run-name", "hist_rescore",
        ])
        assert rescored.overall_total == 28


def test_cli_and_runner_v3_flag_validation(monkeypatch, tmp_path):
    for bad_flag in ("--no-acl", "--rerank", "--citation-check"):
        monkeypatch.setattr("sys.argv", ["cxsim", "ask", "--role", "staff", "--pipeline", "v3", bad_flag, "q"])
        with pytest.raises(SystemExit) as exc:
            cli_main()
        assert exc.value.code == 2
        with pytest.raises(SystemExit) as exc2:
            eval_main(["--pipeline", "v3", bad_flag, "--no-judge", "--output-dir", str(tmp_path)])
        assert exc2.value.code == 2

    # V3 允许搭配全量工具与 checkpoint 参数（用离线重算避免真实网络调用）
    hist = Path("eval/reports/v2_3_c_guardrails_k6_dev_e2e.jsonl")
    if hist.exists():
        rep = eval_main([
            "--split", "dev", "--pipeline", "v3", "--multi-step", "--calculator",
            "--clarification", "--checkpoint-db", str(tmp_path / "cp.db"),
            "--rescore-jsonl", str(hist), "--output-dir", str(tmp_path), "--run-name", "v3_flags_ok",
        ])
        assert rep.overall_total == 28
