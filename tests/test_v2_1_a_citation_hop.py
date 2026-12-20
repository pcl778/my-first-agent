from pathlib import Path
from shutil import copyfile

import pytest

from cxsim_agent.clients import LLMResult
from cxsim_agent.config import Settings
from cxsim_agent.pipelines.v2_graph import run_v2
from cxsim_agent.retrieval.vector_store import VectorStore
from cxsim_agent.schemas import PublicResponse, QueryRequest, UserIdentity
from eval.metrics import evaluate_case, summarize
from eval.runner import main as eval_main
from eval.schemas import EvalCase


class FakeEmbedder:
    def __init__(self):
        self.calls = 0

    def embed_texts(self, texts):
        self.calls += 1
        return [[1.0, 0.0] for _ in texts]


class FakeLLM:
    def __init__(self, text="已查到 [1] [7]"):
        self.text = text
        self.calls = 0
        self.prompts = []

    def generate(self, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        return LLMResult(self.text, 2, 2, 4)


STAFF = UserIdentity(user_id="staff", tenant_id="cxsim", groups=("staff",))
FAB = UserIdentity(user_id="fab_eng", tenant_id="cxsim", groups=("staff", "fab_eng"))


def make_settings(**retrieval):
    return Settings(
        _env_file=None,
        llm_api_key="stub",
        llm_base_url="https://llm.invalid",
        llm_model_name="stub",
        siliconflow_api_key="stub",
        siliconflow_base_url="https://embed.invalid",
        siliconflow_model_name="fake",
        retrieval={"acl_prefilter": True, "top_k": 6, **retrieval},
        agent={"use_multi_step": True, "max_context_chunks": 10},
    )


@pytest.fixture
def store(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for filename in (
        "DOC-ADM-02.md", "DOC-ADM-03.md", "DOC-RMA-02.md",
        "DOC-RMA-03.md", "DOC-RMA-04.md",
    ):
        copyfile(Path("data/corpus") / filename, corpus / filename)
    embedder = FakeEmbedder()
    store = VectorStore(embedder, "fake", tmp_path / "db")
    store.index_corpus(corpus)
    embedder.calls = 0
    return store, embedder


def request(question, user=STAFF):
    return QueryRequest(question=question, user=user, thread_id="v21")


def force_hits(store, chunk_ids):
    original = store.search_with_signals

    def search(question, user, **kwargs):
        hits, decisions, signals, q_vec = original(question, user, **kwargs)
        by_id = {chunk.chunk_id: (chunk, 1.0) for chunk, _ in hits}
        by_id.update({key: (store.chunks[key], 1.0) for key in chunk_ids})
        return [by_id[key] for key in chunk_ids], decisions, signals, q_vec

    store.search_with_signals = search


def test_citation_hop_targets_document_and_reuses_question_vector(store):
    db, embedder = store
    force_hits(db, ["DOC-ADM-03#1", "DOC-ADM-03#2", "DOC-ADM-03#3", "DOC-ADM-02#1", "DOC-ADM-02#2", "DOC-ADM-02#3"])
    response, trace = run_v2(
        request("P6 在北京跨年出差，2025-12-31 和 2026-01-01 两晚房费各 500 元，分别能报多少？"),
        db,
        FakeLLM(),
        make_settings(use_version_filter=True),
    )
    assert response.status == "answered"
    assert trace.node_trace == ["retrieve", "evidence_gate", "expand_references", "agent_step", "finalize"]
    assert trace.route_taken == "v2_1_a_citation_hop"
    assert embedder.calls == 1
    assert trace.tool_calls[0].tool_name == "citation_hop_expand"
    assert {h.chunk_id for h in trace.retrieved_chunks[-3:]} == {
        "DOC-RMA-04#1", "DOC-RMA-04#2", "DOC-RMA-04#3"
    }
    assert len(trace.retrieved_chunks) == 9


def test_citation_hop_acl_denies_target_without_leaking_it(store):
    db, _ = store
    force_hits(db, ["DOC-RMA-03#3"])
    llm = FakeLLM("流转步骤 [1]")
    response, trace = run_v2(
        request("RMA 签批流程怎么走？顺便列出各档现金折让比例", FAB),
        db,
        llm,
        make_settings(use_version_filter=True),
    )
    call = trace.tool_calls[0]
    assert call.result["added_chunk_ids"] == []
    assert "DOC-RMA-02" in call.result["skipped_doc_ids"]
    assert "200000" not in llm.prompts[0] and "折让比例" not in llm.prompts[0].split("问题：")[0]
    assert "折让" not in response.model_dump_json()
    assert all("DOC-RMA-02" not in h.doc_id for h in trace.retrieved_chunks)


def test_citation_hop_version_filter_skips_deprecated_and_keeps_cross_year(store):
    db, _ = store
    force_hits(db, ["DOC-ADM-03#1"])
    _, current_trace = run_v2(
        request("2026 年 P6 在北京住宿上限是多少？"),
        db,
        FakeLLM(),
        make_settings(use_version_filter=True),
    )
    call = current_trace.tool_calls[0]
    assert "DOC-ADM-02" in call.result["skipped_doc_ids"]
    assert not any(h.doc_id == "DOC-ADM-02" for h in current_trace.retrieved_chunks)

    _, cross_trace = run_v2(
        request("2025-12-31 和 2026-01-01 跨年住宿标准分别是多少？"),
        db,
        FakeLLM(),
        make_settings(use_version_filter=True),
    )
    assert any(h.doc_id == "DOC-ADM-02" for h in cross_trace.retrieved_chunks)
    assert any(h.doc_id == "DOC-RMA-04" for h in cross_trace.retrieved_chunks)


def test_scan_top_n_boundary_ignores_tail_doc_references(store):
    db, _ = store
    # 前 3 片均无引用，第 4 片才含 DOC-RMA-04 引用
    force_hits(db, ["DOC-ADM-03#2", "DOC-ADM-03#3", "DOC-ADM-02#1", "DOC-ADM-03#1"])
    _, trace = run_v2(
        request("2026 年住宿超额怎么处理？"),
        db,
        FakeLLM(),
        make_settings(use_version_filter=True),
    )
    assert trace.tool_calls == []
    assert trace.evidence_signals["citation_hop_added"] == 0
    assert not any(h.doc_id == "DOC-RMA-04" for h in trace.retrieved_chunks)


def test_simple_question_has_no_hop_and_retrieval_only_expands(store):
    db, embedder = store
    force_hits(db, ["DOC-ADM-03#2"])
    _, simple = run_v2(request("住宿超额部分怎么处理？"), db, FakeLLM(), make_settings())
    assert simple.tool_calls == []
    assert simple.evidence_signals["citation_hop_added"] == 0

    _, retrieval_only = run_v2(
        request("2026 住宿标准，查 DOC-RMA-04"), db, None, make_settings()
    )
    assert retrieval_only.node_trace == ["retrieve", "evidence_gate", "expand_references", "finalize"]
    assert retrieval_only.route_taken == "v2_1_a_citation_hop"
    assert embedder.calls == 2


def test_final_metrics_and_cli_validation(store, tmp_path):
    db, _ = store
    case = EvalCase(
        case_id="v21", split="dev", category="multi_hop_calc", user=STAFF,
        question="q", expected_chunk_ids=["DOC-ADM-03#1"],
        expected_doc_ids=["DOC-ADM-03"], expect_status="answered",
    )
    _, trace = run_v2(request("q"), db, None, make_settings())
    response = PublicResponse(request_id=trace.request_id, status="rejected", answer_text="资料不足")
    result = evaluate_case(case, [response], [trace], db.chunks, retrieval_only=True)
    report = summarize([result])
    assert result.final_context_chunks == len(trace.retrieved_chunks)
    assert report.avg_final_context_chunks == result.final_context_chunks
    assert report.total_tool_calls == result.tool_calls_count
    for argv in (
        ["--pipeline", "v0", "--multi-step"],
        ["--pipeline", "v2", "--multi-step", "--top-k", "6", "--max-context-chunks", "4"],
    ):
        with pytest.raises(SystemExit) as error:
            eval_main(argv + ["--no-judge", "--output-dir", str(tmp_path)])
        assert error.value.code == 2

    rescored = eval_main([
        "--rescore-jsonl", "eval/reports/v2_0_graph_k6_dev_e2e.jsonl",
        "--no-judge", "--output-dir", str(tmp_path), "--run-name", "rescore-v21a",
    ])
    assert rescored.overall_passed == 20 and rescored.avg_final_context_chunks == 6.0
