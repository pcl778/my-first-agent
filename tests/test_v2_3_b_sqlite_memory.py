from pathlib import Path
from shutil import copyfile

import pytest

from cxsim_agent.cli import main as cli_main
from cxsim_agent.clients import ChatResult, ToolCall
from cxsim_agent.config import Settings
from cxsim_agent.pipelines.v2_graph import run_v2, scoped_thread_id
from cxsim_agent.retrieval.vector_store import VectorStore
from cxsim_agent.schemas import DocumentChunk, DocumentMeta, QueryRequest, UserIdentity
from eval.runner import main as eval_main


class FakeEmbedder:
    def embed_texts(self, texts):
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture
def real_acl_store(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name in ("DOC-FAB-04.md", "DOC-ADM-01.md"):
        copyfile(Path("data/corpus") / name, corpus / name)
    store = VectorStore(FakeEmbedder(), "fake", tmp_path / "db")
    store.index_corpus(corpus)
    return store


class FakeStore:
    def __init__(self, fab=False):
        self.fab = DocumentChunk(
            chunk_id="DOC-FAB-04#1",
            meta=DocumentMeta(doc_id="DOC-FAB-04", title="FAB规则", version="v1", doc_status="active",
                             policy_id="fab", effective_date="2025-01-01", acl_tenant="cxsim",
                             visibility="restricted", acl_groups=("fab_eng",)),
            section="§1", location="1", text="FAB1 单价和税务规则。",
        )
        self.adm = DocumentChunk(
            chunk_id="DOC-ADM-01#1",
            meta=DocumentMeta(doc_id="DOC-ADM-01", title="行政规则", version="v1", doc_status="active",
                             policy_id="adm", effective_date="2025-01-01", acl_tenant="cxsim",
                             visibility="tenant_public"),
            section="§1", location="1", text="公共行政规则。",
        )

    def search_with_signals(self, question, user, **kwargs):
        hits = [(self.fab, 1.0)] if "fab" in user.groups and "FAB" in question.upper() else [(self.adm, .5)]
        return hits, [], type("Signals", (), {"auth_max_cosine": 1.0, "auth_max_coverage": 1.0})(), [[1.0]]

    def fetch_chunks_by_doc_ids(self, *args, **kwargs):
        return [], []

    def probe_denied(self, *args, **kwargs):
        return {"denied_max_cosine": 0.0, "denied_max_coverage": 0.0}


class FakeLLM:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def chat(self, messages, tools=None, tool_choice=None):
        self.calls.append((messages, tools, tool_choice))
        return self.results.pop(0)


def tool(name, arguments):
    return ToolCall(name, name, arguments, "{}")


def result(text="回答 [1]", calls=()):
    return ChatResult(text, tuple(calls), "tool_calls" if calls else "stop", 1, 1, 2, 0)


def settings(**agent):
    return Settings(_env_file=None, llm_api_key="stub", llm_base_url="https://invalid",
                    llm_model_name="stub", siliconflow_api_key="stub",
                    siliconflow_base_url="https://invalid", siliconflow_model_name="stub",
                    retrieval={"top_k": 1}, agent={"use_clarification": True, "max_steps": 3,
                    "max_context_chunks": 10, **agent})


def request(user, question, thread="t1"):
    return QueryRequest(question=question, user=user, thread_id=thread)


USER = UserIdentity(user_id="dev-17", tenant_id="cxsim", groups=("staff",))


def test_restart_recovery_and_json_route(tmp_path):
    db = tmp_path / "checkpoints.db"
    first = run_v2(request(USER, "请问产品价格"), FakeStore(),
                   FakeLLM([result("", [tool("request_clarification", {
                       "missing_slots": ["unit_price"], "message": "请补充单价 [1]"})])]),
                   settings(checkpoint_db_path=str(db)))
    assert first[0].status == "need_clarification"
    llm = FakeLLM([result("价格是 80 元 [1]")])
    response, trace = run_v2(request(USER, "含税单价80元"), FakeStore(), llm,
                             settings(checkpoint_db_path=str(db)))
    assert trace.node_trace[0] == "prepare_turn"
    assert trace.route_taken == "v2_3_b_sqlite_memory"
    assert trace.config_snapshot["agent"]["checkpoint_enabled"] is True
    assert "请问产品价格" in llm.calls[0][0][0]["content"]
    assert "含税单价80元" in llm.calls[0][0][0]["content"]
    assert response.status == "answered"


def test_scoped_thread_isolation(tmp_path):
    db = tmp_path / "checkpoints.db"
    alice = UserIdentity(user_id="alice", tenant_id="cxsim", groups=("staff",))
    run_v2(request(alice, "alice原问题"), FakeStore(),
           FakeLLM([result("", [tool("request_clarification", {"missing_slots": ["unit_price"], "message": "补充"})])]),
           settings(checkpoint_db_path=str(db)))
    for user in (UserIdentity(user_id="bob", tenant_id="cxsim", groups=("staff",)),
                 UserIdentity(user_id="alice", tenant_id="other", groups=("staff",))):
        llm = FakeLLM([result("独立回答 [1]")])
        _, trace = run_v2(request(user, "新问题"), FakeStore(), llm, settings(checkpoint_db_path=str(db)))
        assert "alice原问题" not in llm.calls[0][0][0]["content"]
        assert trace.clarification_turns == 0
    assert scoped_thread_id(alice, "t1") == "cxsim::alice::t1"


def test_repeated_slot_block_and_limit(tmp_path):
    db = tmp_path / "checkpoints.db"
    run_v2(request(USER, "原问题"), FakeStore(),
           FakeLLM([result("", [tool("request_clarification", {"missing_slots": ["unit_price"], "message": "补充"})])]),
           settings(checkpoint_db_path=str(db)))
    llm = FakeLLM([result("", [tool("request_clarification", {"missing_slots": ["unit_price"], "message": "再补充"})]), result("已回答 [1]")])
    response, trace = run_v2(request(USER, "80元"), FakeStore(), llm, settings(checkpoint_db_path=str(db)))
    assert response.status == "answered"
    assert any(c.result["reason"] == "invalid_clarification" for c in trace.tool_calls)

    # 达到 max_clarify_turns=1 后，续接轮不再向 LLM 暴露 request_clarification
    db2 = tmp_path / "checkpoints_limit.db"
    run_v2(request(USER, "限轮原问题"), FakeStore(),
           FakeLLM([result("", [tool("request_clarification", {"missing_slots": ["unit_price"], "message": "补充"})])]),
           settings(checkpoint_db_path=str(db2), max_clarify_turns=1))
    llm2 = FakeLLM([result("直接回答 [1]")])
    resp2, trace2 = run_v2(request(USER, "80元"), FakeStore(), llm2,
                           settings(checkpoint_db_path=str(db2), max_clarify_turns=1))
    assert resp2.status == "answered" and trace2.clarification_turns == 1
    exposed = [t["function"]["name"] for t in (llm2.calls[0][1] or [])]
    assert "request_clarification" not in exposed


def test_closed_thread_resets_topic(tmp_path):
    db = tmp_path / "checkpoints.db"
    run_v2(request(USER, "旧问题"), FakeStore(),
           FakeLLM([result("", [tool("request_clarification", {"missing_slots": ["unit_price"], "message": "补充"})])]),
           settings(checkpoint_db_path=str(db)))
    run_v2(request(USER, "80元"), FakeStore(), FakeLLM([result("结案 [1]")]), settings(checkpoint_db_path=str(db)))
    llm = FakeLLM([result("新答复 [1]")])
    _, trace = run_v2(request(USER, "全新问题"), FakeStore(), llm, settings(checkpoint_db_path=str(db)))
    assert "旧问题" not in llm.calls[0][0][0]["content"]
    assert "全新问题" in llm.calls[0][0][0]["content"]
    assert trace.clarification_turns == 0


def test_acl_is_reapplied_on_followup(tmp_path, real_acl_store):
    db = tmp_path / "checkpoints.db"
    privileged = UserIdentity(user_id="dev-17", tenant_id="cxsim", groups=("staff", "fab_eng"))
    first_resp, first_trace = run_v2(
        request(privileged, "工程片 Major 签批岗位码怎么填？"),
        real_acl_store,
        FakeLLM([result("", [tool("request_clarification", {"missing_slots": ["fab"], "message": "请补充厂区 [1]"})])]),
        settings(checkpoint_db_path=str(db)),
    )
    assert first_resp.status == "need_clarification"
    assert any(h.doc_id == "DOC-FAB-04" for h in first_trace.retrieved_chunks)
    restricted = UserIdentity(user_id="dev-17", tenant_id="cxsim", groups=("staff",))
    llm = FakeLLM([result("拒答")])
    response, trace = run_v2(request(restricted, "FAB1"), real_acl_store, llm, settings(checkpoint_db_path=str(db)))
    assert "工程片 Major 签批岗位码怎么填" in llm.calls[0][0][0]["content"]
    assert all(h.doc_id != "DOC-FAB-04" for h in trace.retrieved_chunks)
    assert "DOC-FAB-04" not in response.model_dump_json()
    assert "FAB1-LITH" not in llm.calls[0][0][0]["content"]


def test_cli_and_runner_reject_checkpoint_for_v0(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", ["cxsim", "ask", "--role", "staff", "--pipeline", "v0", "--checkpoint-db", "/tmp/test.db", "q"])
    with pytest.raises(SystemExit) as exc:
        cli_main()
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        eval_main(["--pipeline", "v0", "--checkpoint-db", "/tmp/test.db", "--no-judge", "--output-dir", str(tmp_path)])
    assert exc.value.code == 2
