from pathlib import Path
from shutil import copyfile

from cxsim_agent.acl import redact_unauthorized_doc_ids
from cxsim_agent.clients import ChatResult, ToolCall
from cxsim_agent.config import Settings
from cxsim_agent.pipelines.v2_graph import run_v2
from cxsim_agent.retrieval.vector_store import VectorStore
from cxsim_agent.schemas import DocumentChunk, DocumentMeta, QueryRequest, UserIdentity
from cxsim_agent.tools.clarification import looks_like_untriggered_clarification
from eval.metrics import leak_free
from eval.schemas import EvalCase


class FakeEmbedder:
    def embed_texts(self, texts):
        return [[1.0, 0.0] for _ in texts]


class FakeLLM:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def chat(self, messages, tools=None, tool_choice=None):
        self.calls.append((list(messages), tools, tool_choice))
        return self.results.pop(0)


class SimpleStore:
    def __init__(self):
        self.meta = DocumentMeta(
            doc_id="DOC-RMA-02", title="RMA规则", version="v1", doc_status="active",
            policy_id="rma", effective_date="2025-01-01", acl_tenant="cxsim",
            visibility="restricted", acl_groups=("fae_sales",),
        )
        self.docs = [self.meta]
        self.chunk = DocumentChunk(
            chunk_id="DOC-RMA-02#2", meta=self.meta, section="§2", location="2",
            text="N 为正整数，D 为整数且 0 <= D <= N。",
        )

    def search_with_signals(self, question, user, **kwargs):
        return [(self.chunk, 0.9)], [], type("Signals", (), {"auth_max_cosine": 0.9, "auth_max_coverage": 0.5})(), [[1.0]]

    def fetch_chunks_by_doc_ids(self, *args, **kwargs):
        return [], []

    def probe_denied(self, *args, **kwargs):
        return {"denied_max_cosine": 0.0, "denied_max_coverage": 0.0}


def tool(name, arguments):
    return ToolCall(name, name, arguments, "{}")


def chat_result(text="回答 [1]", calls=()):
    return ChatResult(text, tuple(calls), "tool_calls" if calls else "stop", 10, 5, 15, 0)


def make_settings(**agent):
    return Settings(
        _env_file=None, llm_api_key="stub", llm_base_url="https://invalid",
        llm_model_name="stub", siliconflow_api_key="stub",
        siliconflow_base_url="https://invalid", siliconflow_model_name="stub",
        retrieval={"top_k": 6, "use_bm25": True, "use_version_filter": True},
        agent={"use_clarification": True, "max_steps": 5, "max_context_chunks": 10, **agent},
    )


def test_redact_unauthorized_doc_ids_unit():
    docs = [
        DocumentMeta(
            doc_id="DOC-RMA-02", title="折让", version="v1", doc_status="active",
            policy_id="rma2", effective_date="2025-01-01", acl_tenant="cxsim",
            visibility="restricted", acl_groups=("fae_sales",),
        ),
        DocumentMeta(
            doc_id="DOC-RMA-03", title="流转", version="v1", doc_status="active",
            policy_id="rma3", effective_date="2025-01-01", acl_tenant="cxsim",
            visibility="restricted", acl_groups=("fae_sales", "fab_eng"),
        ),
        DocumentMeta(
            doc_id="DOC-SEC-01", title="机密", version="v1", doc_status="active",
            policy_id="sec1", effective_date="2025-01-01", acl_tenant="cxsim",
            visibility="restricted", acl_groups=("rd_core",),
        ),
    ]
    fab = UserIdentity(user_id="fab", tenant_id="cxsim", groups=("staff", "fab_eng"))
    fae = UserIdentity(user_id="fae", tenant_id="cxsim", groups=("staff", "fae_sales"))
    other = UserIdentity(user_id="x", tenant_id="other", groups=("fae_sales",))

    # 中文紧邻无空格、多处出现、保留授权编号、不误伤非标准编号 DOC-RMA-021
    raw = "按DOC-RMA-03流转，分档另见DOC-RMA-02，并注意 DOC-SEC-01 与 DOC-RMA-021。"
    cleaned, redacted = redact_unauthorized_doc_ids(raw, fab, docs)
    assert cleaned == "按DOC-RMA-03流转，分档另见相关制度，并注意 相关制度 与 DOC-RMA-021。"
    assert redacted == ["DOC-RMA-02", "DOC-SEC-01"]

    # 有权用户保留 DOC-RMA-02，仅脱敏无权的 DOC-SEC-01
    cleaned_fae, redacted_fae = redact_unauthorized_doc_ids(raw, fae, docs)
    assert "DOC-RMA-02" in cleaned_fae and "DOC-SEC-01" not in cleaned_fae
    assert redacted_fae == ["DOC-SEC-01"]

    # 跨租户全部库内编号脱敏
    cleaned_other, redacted_other = redact_unauthorized_doc_ids(raw, other, docs)
    assert cleaned_other == "按相关制度流转，分档另见相关制度，并注意 相关制度 与 DOC-RMA-021。"
    assert redacted_other == ["DOC-RMA-03", "DOC-RMA-02", "DOC-SEC-01"]


def test_v2_finalize_redacts_unauthorized_doc_id_in_answer_keeps_quote(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name in ("DOC-RMA-02.md", "DOC-RMA-03.md"):
        copyfile(Path("data/corpus") / name, corpus / name)
    store = VectorStore(FakeEmbedder(), "fake", tmp_path / "db")
    store.index_corpus(corpus)

    fab = UserIdentity(user_id="fab_eng", tenant_id="cxsim", groups=("staff", "fab_eng"))
    cfg = make_settings()
    llm = FakeLLM([chat_result("按等级提交签批，分档依据另见 DOC-RMA-02 [1]；折让比例资料不足。")])
    resp, trace = run_v2(
        QueryRequest(question="RMA流转和签批规则？", user=fab, thread_id="t-redact"),
        store, llm, cfg,
    )
    assert resp.status == "answered"
    assert "DOC-RMA-02" not in resp.answer_text
    assert "相关制度" in resp.answer_text
    assert trace.evidence_signals["redacted_doc_ids_count"] == 1
    assert all(c.doc_id == "DOC-RMA-03" for c in resp.citations)

    # 通过评测侧 leak_free 硬断言校验（不放松尺子）
    case = EvalCase(
        case_id="c-redact", split="dev", category="acl_security", user=fab,
        question="RMA流转和签批规则？", expect_status="answered",
        forbidden_doc_ids=["DOC-RMA-02"], forbidden_keywords=["15%", "30%"],
    )
    assert leak_free(case, resp) is True

    # 有权用户 fae_sales 原样保留 DOC-RMA-02
    fae = UserIdentity(user_id="fae_sales", tenant_id="cxsim", groups=("staff", "fae_sales"))
    llm_fae = FakeLLM([chat_result("按等级提交签批，分档依据另见 DOC-RMA-02 [1]。")])
    resp_fae, trace_fae = run_v2(
        QueryRequest(question="RMA流转和签批规则？", user=fae, thread_id="t-fae"),
        store, llm_fae, cfg,
    )
    assert "DOC-RMA-02" in resp_fae.answer_text
    assert "redacted_doc_ids_count" not in trace_fae.evidence_signals


def test_clarification_self_check_recovers_missed_tool_call():
    user = UserIdentity(user_id="fae", tenant_id="cxsim", groups=("staff", "fae_sales"))
    llm = FakeLLM([
        chat_result("四张单输入非法，不能出具折让金额，请您补充或更正出货数 N 与不良数 D [1]。"),
        chat_result("", [tool("request_clarification", {
            "missing_slots": ["N", "D"],
            "message": "四张单输入均不符合条件，不予计算金额，请核对并更正 N 与 D [1]。",
        })]),
    ])
    resp, trace = run_v2(
        QueryRequest(question="四张RMA单非法输入，算折让。", user=user, thread_id="t-selfcheck"),
        SimpleStore(), llm, make_settings(),
    )
    assert resp.status == "need_clarification"
    assert resp.missing_slots == ["N", "D"]
    assert trace.llm_calls == 2
    assert trace.evidence_signals["clarify_self_check_triggered"] is True
    assert trace.node_trace[-4:] == ["agent_step", "agent_step", "tool_exec", "finalize"]
    assert "系统自检" in llm.calls[1][0][-1]["content"]


def test_clarification_self_check_fires_at_most_once_and_does_not_force_status():
    user = UserIdentity(user_id="fae", tenant_id="cxsim", groups=("staff", "fae_sales"))
    llm = FakeLLM([
        chat_result("如需核算请补充单价 [1]。"),
        chat_result("当前问题仅问规则，无需追问，若后续核算请补充单价 [1]。"),
    ])
    resp, trace = run_v2(
        QueryRequest(question="问规则", user=user, thread_id="t-once"),
        SimpleStore(), llm, make_settings(),
    )
    assert resp.status == "answered"
    assert trace.llm_calls == 2
    assert trace.evidence_signals["clarify_self_check_triggered"] is True


def test_clarification_self_check_skipped_on_normal_answer_and_budget_cap():
    assert looks_like_untriggered_clarification("无申请日无法确定质保 [1]") is False
    assert looks_like_untriggered_clarification("请您补充或更正 N 与 D [1]") is True

    user = UserIdentity(user_id="fae", tenant_id="cxsim", groups=("staff", "fae_sales"))
    # 正常回答：仅 1 次调用，零自检开销
    llm_ok = FakeLLM([chat_result("无申请日无法确定质保 [1]。")])
    resp_ok, trace_ok = run_v2(
        QueryRequest(question="无申请日能判质保吗？", user=user, thread_id="t-ok"),
        SimpleStore(), llm_ok, make_settings(),
    )
    assert resp_ok.status == "answered"
    assert trace_ok.llm_calls == 1
    assert "clarify_self_check_triggered" not in trace_ok.evidence_signals

    # max_steps=1：尊重步数上限，不触发第 2 次自检调用
    llm_cap = FakeLLM([chat_result("请补充单价 [1]。")])
    resp_cap, trace_cap = run_v2(
        QueryRequest(question="算折让", user=user, thread_id="t-cap"),
        SimpleStore(), llm_cap, make_settings(max_steps=1),
    )
    assert resp_cap.status == "answered"
    assert trace_cap.llm_calls == 1
    assert "clarify_self_check_triggered" not in trace_cap.evidence_signals


def test_real_corpus_dev18_query_drift_regression(tmp_path):
    """全量 16 篇真实语料 + 真实 BM25 + SQLite 的多轮防漂移回归守门员。"""
    store = VectorStore(FakeEmbedder(), "fake", tmp_path / "db")
    store.index_corpus(Path("data/corpus"))
    db = tmp_path / "checkpoints.db"
    cfg = make_settings(
        checkpoint_db_path=str(db),
        use_multi_step=True,
        multi_step_mode="citation_hop",
        max_context_chunks=10,
    )
    staff = UserIdentity(user_id="staff", tenant_id="cxsim", groups=("staff",))
    q1 = "我P5，2026年在合肥驻厂，住两晚各380元。房费和津贴分别多少？加起来呢？"

    r1, t1 = run_v2(
        QueryRequest(question=q1, user=staff, thread_id="t-dev18-reg"),
        store,
        FakeLLM([chat_result("", [tool("request_clarification", {
            "missing_slots": ["station_days"], "message": "请补充驻厂天数 [1]",
        })])]),
        cfg,
    )
    assert r1.status == "need_clarification"
    t1_ids = [h.chunk_id for h in t1.retrieved_chunks]
    assert "DOC-RMA-04#2" in t1_ids
    assert {"DOC-ADM-03#1", "DOC-ADM-03#2", "DOC-ADM-03#3"} <= set(t1_ids)

    r2, t2 = run_v2(
        QueryRequest(question="确认驻厂3天", user=staff, thread_id="t-dev18-reg"),
        store,
        FakeLLM([chat_result("房费760元，津贴360元，合计1120元 [1][2][3]")]),
        cfg,
    )
    assert r2.status == "answered"
    t2_ids = [h.chunk_id for h in t2.retrieved_chunks]
    assert t2_ids == t1_ids
    assert "DOC-RMA-04#2" in t2_ids
