from pathlib import Path
from shutil import copyfile

import pytest

from cxsim_agent.cli import main as cli_main
from cxsim_agent.clients import ChatResult, ToolCall
from cxsim_agent.config import Settings
from cxsim_agent.pipelines.v0_naive import REFUSAL
from cxsim_agent.pipelines.v2_graph import run_v2
from cxsim_agent.retrieval.vector_store import VectorStore
from cxsim_agent.schemas import QueryRequest, UserIdentity
from eval.runner import main as eval_main


class FakeEmbedder:
    def __init__(self):
        self.calls = 0

    def embed_texts(self, texts):
        self.calls += 1
        return [[1.0, 0.0] for _ in texts]


class FakeChatLLM:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def chat(self, messages, tools=None, tool_choice=None):
        self.calls.append((messages, tools, tool_choice))
        result = self.results.pop(0)
        return result


STAFF = UserIdentity(user_id="staff", tenant_id="cxsim", groups=("staff",))
FAB = UserIdentity(user_id="fab_eng", tenant_id="cxsim", groups=("staff", "fab_eng"))


def result(text="答案 [1]", calls=(), tokens=(3, 2, 5, 1)):
    return ChatResult(
        text=text,
        tool_calls=tuple(calls),
        finish_reason="tool_calls" if calls else "stop",
        prompt_tokens=tokens[0],
        completion_tokens=tokens[1],
        total_tokens=tokens[2],
        reasoning_tokens=tokens[3],
    )


def settings(**agent):
    retrieval = {"acl_prefilter": True, "top_k": 6}
    if "use_version_filter" in agent:
        retrieval["use_version_filter"] = agent.pop("use_version_filter")
    return Settings(
        _env_file=None,
        llm_api_key="stub",
        llm_base_url="https://llm.invalid",
        llm_model_name="stub",
        siliconflow_api_key="stub",
        siliconflow_base_url="https://embed.invalid",
        siliconflow_model_name="fake",
        retrieval=retrieval,
        agent={
            "use_multi_step": True,
            "multi_step_mode": "agent_tool",
            "max_context_chunks": 10,
            **agent,
        },
    )


@pytest.fixture
def store(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for filename in (
        "DOC-ADM-02.md", "DOC-ADM-03.md", "DOC-RMA-02.md", "DOC-RMA-03.md", "DOC-RMA-04.md",
    ):
        copyfile(Path("data/corpus") / filename, corpus / filename)
    embedder = FakeEmbedder()
    store = VectorStore(embedder, "fake", tmp_path / "db")
    store.index_corpus(corpus)
    embedder.calls = 0
    return store, embedder


def request(question, user=STAFF):
    return QueryRequest(question=question, user=user, thread_id="v21b")


def test_agent_tool_closes_subquery_loop_and_backfills_citation(store, monkeypatch):
    db, _ = store
    initial = [f"DOC-ADM-03#{i}" for i in (1, 2, 3)] + [f"DOC-RMA-04#{i}" for i in (1, 3)] + ["DOC-RMA-03#1"]
    original = db.search_with_signals
    monkeypatch.setattr(db, "search_with_signals", lambda *a, **k: (
        [(db.chunks[key], 1.0) for key in initial],
        original(*a, **k)[1],
        original(*a, **k)[2],
        original(*a, **k)[3],
    ))
    monkeypatch.setattr(db, "search_subquery", lambda *a, **k: [(db.chunks["DOC-RMA-04#2"], 0.9)])
    llm = FakeChatLLM([
        result("我先查一下", [ToolCall("tc1", "search_knowledge", {"query": "北京 住宿城市分档"}, '{"query":"北京 住宿城市分档"}')]),
        result("北京是一线城市。[7]", tokens=(4, 3, 7, 2)),
    ])
    response, trace = run_v2(request("2026 年北京住宿标准？"), db, llm, settings())
    assert trace.node_trace == ["retrieve", "evidence_gate", "agent_step", "tool_exec", "agent_step", "finalize"]
    assert trace.route_taken == "v2_1_b_agent_tool"
    assert trace.steps == trace.llm_calls == 2
    assert trace.token_usage["total_tokens"] == 12
    assert response.answer_text == "北京是一线城市。[7]"
    assert "我先查一下" not in response.answer_text
    assert [c.ref_id for c in response.citations] == [7]
    assert response.citations[0].doc_id == "DOC-RMA-04"
    assert trace.evidence_signals["agent_added_chunks"] == 1
    assert llm.calls[0][1] and llm.calls[0][1][0]["function"]["parameters"]["additionalProperties"] is False


def test_agent_tool_acl_and_version_filters_do_not_leak(store):
    db, _ = store
    llm = FakeChatLLM([
        result("查一下", [ToolCall("x", "search_knowledge", {"query": "现金折让比例 200000"}, "{}")]),
        result(REFUSAL),
    ])
    response, trace = run_v2(request("RMA 签批流程", FAB), db, llm, settings())
    assert all("DOC-RMA-02" not in h.doc_id for h in trace.retrieved_chunks)
    assert "DOC-RMA-02" not in response.model_dump_json()
    assert "200000" not in llm.calls[1][0][-1]["content"]

    current = FakeChatLLM([
        result("查", [ToolCall("x", "search_knowledge", {"query": "住宿标准"}, "{}")]),
        result("当前标准 [1]"),
    ])
    _, current_trace = run_v2(request("2026 年现行住宿标准"), db, current, settings(use_version_filter=True))
    assert not any(h.doc_id == "DOC-ADM-02" for h in current_trace.retrieved_chunks)


def test_search_subquery_respects_exclusions_without_truncating_new_chunks(store):
    db, _ = store
    all_staff_ids = [
        c.chunk_id for c in db.chunks.values()
        if c.meta.doc_id in {"DOC-ADM-03", "DOC-RMA-04"}
    ]
    keep_last = all_staff_ids[-1]
    excluded = set(all_staff_ids[:-1])
    for use_bm25 in (False, True):
        hits = db.search_subquery(
            "北京 城市分档",
            version_context="2026 年现行住宿标准",
            user=STAFF,
            top_k=3,
            use_version_filter=True,
            use_bm25=use_bm25,
            exclude_chunk_ids=excluded,
        )
        assert [c.chunk_id for c, _ in hits] == [keep_last]


def test_agent_tool_rejects_bad_calls_and_disables_tools_on_last_step(store):
    db, _ = store
    calls = [
        ToolCall("a", "search_knowledge", {"query": "住宿标准"}, "{}"),
        ToolCall("b", "search_knowledge", {"query": "住宿标准"}, "{}"),
        ToolCall("c", "other", {"query": "x"}, "{}"),
        ToolCall("d", "search_knowledge", {"query": ""}, "{}"),
        ToolCall("e", "search_knowledge", {"query": "新的子问题"}, "{}"),
    ]
    llm = FakeChatLLM([result("查", calls), result("最终答案 [1]")])
    response, trace = run_v2(request("简单题"), db, llm, settings(max_search_calls=1, max_steps=3))
    reasons = [call.result["reason"] for call in trace.tool_calls]
    assert reasons == ["", "duplicate_query", "unknown_tool", "empty_query", "search_limit_reached"]
    assert llm.calls[1][1] is None
    assert response.status == "answered"

    limited = FakeChatLLM([result("过预算", tokens=(2, 2, 10, 0))])
    response, trace = run_v2(request("预算题"), db, limited, settings(token_budget=5))
    assert response.status == "rejected" and trace.internal_reason == "budget_exceeded"


def test_agent_tool_direct_answer_and_refusal_audit(store):
    db, _ = store
    direct = FakeChatLLM([result("直接回答 [1]")])
    _, direct_trace = run_v2(request("简单题"), db, direct, settings())
    assert direct_trace.steps == 1 and direct_trace.tool_calls == []

    refused = FakeChatLLM([
        result("查", [ToolCall("x", "search_knowledge", {"query": "关联章节"}, "{}")]),
        result(REFUSAL),
    ])
    _, refused_trace = run_v2(request("复杂题"), db, refused, settings())
    assert "post_reject_audit" in refused_trace.node_trace
    assert refused_trace.evidence_signals["probe_source"] == "llm_rejected"


def test_search_subquery_empty_and_acl_preflight_are_zero_embedding(store):
    db, embedder = store
    assert db.search_subquery("  ", version_context="q", user=STAFF) == []
    assert db.search_subquery("q", version_context="q", user=STAFF, top_k=0) == []
    assert embedder.calls == 0
    hits = db.search_subquery("现金折让比例", version_context="q", user=FAB, top_k=3)
    assert all(hit[0].meta.acl_tenant == "cxsim" and hit[0].meta.visibility != "restricted" or hit[0].meta.acl_groups for hit in hits)
    assert all(hit[0].meta.doc_id != "DOC-RMA-02" for hit in hits)


def test_cli_and_runner_search_call_validation(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", ["cxsim", "ask", "--role", "staff", "--pipeline", "v2", "--max-search-calls", "0", "q"])
    with pytest.raises(SystemExit) as error:
        cli_main()
    assert error.value.code == 2
    for value in ("0", "6"):
        with pytest.raises(SystemExit) as error:
            eval_main(["--pipeline", "v2", "--max-search-calls", value, "--no-judge", "--output-dir", str(tmp_path)])
        assert error.value.code == 2
    monkeypatch.setattr("eval.runner.load_cases", lambda split: [])
    with pytest.raises(ValueError, match="评测集为空"):
        eval_main(["--pipeline", "v2", "--multi-step", "--multi-step-mode", "agent_tool", "--max-search-calls", "2", "--no-judge", "--output-dir", str(tmp_path)])
