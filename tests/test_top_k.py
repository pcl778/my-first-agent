import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from cxsim_agent import cli
from cxsim_agent.clients import LLMResult
from cxsim_agent.config import RetrievalConfig, Settings
from cxsim_agent.ingest import load_corpus
from cxsim_agent.retrieval.vector_store import VectorStore
from cxsim_agent.schemas import ChunkHit
from eval.metrics import evaluate_case, is_retrieval_dependent, summarize
from eval.runner import load_cases, main
from eval.schemas import CaseEvalResult

DEV = load_cases("dev")
LEGACY = Path("eval/reports/v1_1_dev_e2e.jsonl")


@pytest.mark.parametrize("k", [6, 7, 10])
def test_runner_top_k(tmp_path, monkeypatch, k):
    settings = Settings(
        _env_file=None,
        llm_api_key="stub",
        llm_base_url="stub",
        llm_model_name="stub",
        siliconflow_api_key="stub",
        siliconflow_base_url="stub",
        siliconflow_model_name="stub",
    )
    embed = Mock()
    embed.embed_texts.side_effect = lambda texts: [
        [1.0, i / 20] for i in range(len(texts))
    ]
    store = VectorStore(embed, "stub", tmp_path / "db")
    search = Mock(wraps=store.search)
    monkeypatch.setattr(store, "search", search)
    monkeypatch.setattr("eval.runner.Settings", lambda: settings)
    monkeypatch.setattr(
        "cxsim_agent.retrieval.vector_store.VectorStore", Mock(return_value=store)
    )
    monkeypatch.setattr("cxsim_agent.clients.SiliconFlowEmbeddingClient", Mock())
    llm = Mock()
    llm.generate.return_value = LLMResult("测试", 8, 1, 9)
    monkeypatch.setattr(
        "cxsim_agent.clients.OpenAICompatLLMClient", Mock(return_value=llm)
    )
    report = main(
        [
            "--no-judge",
            "--bm25",
            "--top-k",
            str(k),
            "--output-dir",
            str(tmp_path),
            "--run-name",
            "offline",
        ]
    )
    assert report.context_k == k and report.avg_prompt_tokens == 8
    assert search.call_count == llm.generate.call_count == len(DEV)
    for call, generation, row in zip(
        search.call_args_list, llm.generate.call_args_list, report.results, strict=True
    ):
        assert (
            f"\n[{k}] " in generation.args[0]
            and f"\n[{k + 1}] " not in generation.args[0]
        )
        trace = row.traces[-1]
        assert call.kwargs["top_k"] == len(trace.retrieved_chunks) == k
        assert trace.config_snapshot["retrieval"]["top_k"] == row.context_k == k
        assert trace.route_taken == "v1_4_top_k"
    assert f"top_k={k}" in (tmp_path / "offline.md").read_text()


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_top_k(k, monkeypatch):
    with pytest.raises(ValidationError):
        RetrievalConfig(top_k=k)
    with pytest.raises(SystemExit) as error:
        main(["--top-k", str(k)])
    assert error.value.code == 2
    monkeypatch.setattr(
        sys, "argv", ["cxsim", "ask", "--role", "staff", "--top-k", str(k), "问题"]
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


@pytest.mark.parametrize("k", [5, 6, 7, 10])
def test_dynamic_metrics(k):
    case = next(c for c in DEV if len(c.expected_chunk_ids) == 7)
    chunks = {c.chunk_id: c for c in load_corpus(Path("data/corpus"))[1]}
    old = CaseEvalResult.model_validate_json(LEGACY.read_text().splitlines()[0])
    trace = old.traces[0]
    trace.config_snapshot = {} if k == 5 else {"retrieval": {"top_k": k}}
    trace.retrieved_chunks = [
        ChunkHit(chunk_id=key, doc_id=chunks[key].meta.doc_id, score=1)
        for key in case.expected_chunk_ids
    ]
    trace.token_usage = {"prompt_tokens": 8}
    first = trace.model_copy(update={"token_usage": {"prompt_tokens": 3}})
    row = evaluate_case(
        case, old.responses * 2, [first, trace], chunks, retrieval_only=True
    )
    assert row.context_k == k and row.prompt_tokens == 11
    assert row.recall_at_5 == row.theoretical_max_recall_at_5 == 5 / 7
    assert row.missing_chunks == case.expected_chunk_ids[5:]
    assert row.recall_at_k == row.theoretical_max_recall_at_k == min(k, 7) / 7
    assert row.missing_chunks_at_k == case.expected_chunk_ids[k:]
    assert row.multi_hop_chunk_complete_at_k is (k >= 7)
    trace.retrieved_chunks = trace.retrieved_chunks[:2]
    short = evaluate_case(case, old.responses, [trace], chunks, retrieval_only=True)
    assert short.theoretical_max_recall_at_k == row.theoretical_max_recall_at_k
    report = summarize([row, short])
    assert report.avg_prompt_tokens == 9.5
    assert (
        report.chunk_recall_at_k
        == report.multi_hop_chunk_recall_at_k
        == (row.recall_at_k + 2 / 7) / 2
    )
    assert report.multi_hop_chunk_completeness_at_k == (0.5 if k >= 7 else 0)


def test_legacy_e2e_rescore(tmp_path, monkeypatch):
    assert len(DEV) == 28 and sum(map(is_retrieval_dependent, DEV)) == 14
    monkeypatch.setattr("eval.runner.Settings", Mock(side_effect=AssertionError))
    report = main(
        [
            "--rescore-jsonl",
            str(LEGACY),
            "--output-dir",
            str(tmp_path),
            "--run-name",
            "rescored",
        ]
    )
    assert (
        report.context_k == 5 and report.chunk_recall_at_k == report.chunk_recall_at_5
    )
    assert report.avg_prompt_tokens == 31417 / 28
    assert (report.overall_passed, report.overall_total) == (13, 28)
    assert report.overall_pass_rate == 13 / 28
    assert (report.retrieval_subset_passed, report.retrieval_subset_total) == (9, 14)
    assert report.retrieval_subset_pass_rate == 9 / 14
    assert report.retrieval_subset_cost_per_success == 23791 / 9
    md = (tmp_path / "rescored.md").read_text()
    assert "(13/28)" in md and "(9/14)" in md and "top_k=5" in md
    failed = report.retrieval_subset_failed_case_ids
    assert len(failed) == 5 and ", ".join(failed) in md
    for key in (
        "chunk_recall_at_k",
        "multi_hop_chunk_completeness_at_k",
        "avg_prompt_tokens",
        "faithfulness_rate",
        "p95_latency_ms",
        "cost_per_success",
    ):
        assert f"| {key} |" in md
