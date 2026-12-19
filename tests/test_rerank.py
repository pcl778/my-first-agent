import sys
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from pydantic import ValidationError

from cxsim_agent import cli
from cxsim_agent.clients import LLMResult, RerankResult, SiliconFlowRerankerClient
from cxsim_agent.config import RetrievalConfig, Settings
from cxsim_agent.pipelines.v0_naive import run_v0
from cxsim_agent.retrieval.vector_store import VectorStore
from cxsim_agent.schemas import QueryRequest, UserIdentity
from eval import runner

STAFF = UserIdentity(user_id="staff", tenant_id="cxsim", groups=["staff"])
REQUEST = QueryRequest(question="现行 P6 北京住宿", user=STAFF, thread_id="test")
ORDER = [6, 8, 0, 1, 2, 3, 4, 5, 9, 7]


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        llm_api_key="stub",
        llm_base_url="https://llm.invalid",
        llm_model_name="stub",
        siliconflow_api_key="stub-key",
        siliconflow_base_url="https://embed.invalid/v1/",
        siliconflow_model_name="stub",
        retrieval={
            "top_k": 6,
            "use_rerank": True,
            "acl_prefilter": False,
            "use_bm25": True,
            "use_version_filter": True,
        },
    )


@pytest.fixture
def store(tmp_path):
    embedder = Mock()
    embedder.embed_texts.side_effect = lambda texts: [
        [1.0, i / 20] for i in range(len(texts))
    ]
    store = VectorStore(embedder, "stub", tmp_path / "db")
    store.index_corpus(Path("data/corpus"))
    return store


class FakeReranker:
    def __init__(self):
        self.calls = []

    def rerank(self, query, documents, top_n):
        self.calls.append((query, documents, top_n))
        return RerankResult(ORDER[:top_n], [1 - i / 10 for i in range(top_n)], 123)


def test_staff_isolation_without_other_filters(store, settings):
    settings.retrieval.use_version_filter = settings.retrieval.use_bm25 = False
    settings.retrieval.rerank_candidates = len(store.chunks)
    fake = FakeReranker()
    _, trace = run_v0(REQUEST, store, MockLLM(), settings, fake)
    assert trace.config_snapshot["retrieval"]["acl_prefilter"] is True
    ((_, documents, _),) = fake.calls
    public = [c for c in store.chunks.values() if c.meta.visibility == "tenant_public"]
    assert sorted(documents) == sorted(
        f"{c.meta.title} · {c.section}\n{c.text}" for c in public
    )
    for prefix in ("DOC-SEC-", "DOC-FAB-"):
        restricted = [
            c for c in store.chunks.values() if c.meta.doc_id.startswith(prefix)
        ]
        assert restricted and not any(prefix in text for text in documents)
        assert all(c.text not in text for c in restricted for text in documents)


class MockLLM:
    def generate(self, prompt):
        self.prompt = prompt
        return LLMResult("测试 [1]", 20, 4, 24)


def test_promote_and_compress(store, settings, monkeypatch):
    original = store.rank_all(
        REQUEST.question, STAFF, use_version_filter=True, use_bm25=True
    )
    chunks = [c for c, _ in original[:10]]
    search = Mock(wraps=store.search)
    monkeypatch.setattr(store, "search", search)
    fake, llm = FakeReranker(), MockLLM()
    response, trace = run_v0(REQUEST, store, llm, settings, fake)
    search.assert_called_once_with(
        REQUEST.question,
        STAFF,
        top_k=10,
        acl_prefilter=True,
        use_version_filter=True,
        use_bm25=True,
    )
    documents = [f"{c.meta.title} · {c.section}\n{c.text}" for c in chunks]
    assert fake.calls == [(REQUEST.question, documents, 6)]
    assert [h.chunk_id for h in trace.retrieved_chunks] == [
        chunks[i].chunk_id for i in ORDER[:6]
    ]
    assert trace.retrieved_chunks[0].score == 1.0
    assert response.citations[0].quote == chunks[6].text.strip()
    context = "\n\n".join(f"[{j}] {documents[i]}" for j, i in enumerate(ORDER[:6], 1))
    assert f"资料：\n{context}\n问题：" in llm.prompt
    assert trace.route_taken == "v1_5_rerank"
    snapshot = trace.config_snapshot["retrieval"]
    assert snapshot["rerank_model"] == settings.siliconflow_rerank_model
    assert snapshot["score_type"] == "rerank" and not snapshot["rerank_fallback"]
    assert trace.token_usage == {
        "rerank_input_tokens": 123,
        "prompt_tokens": 20,
        "completion_tokens": 4,
        "total_tokens": 24,
    }
    times = trace.latency_ms
    assert times["rerank_ms"] > 0
    assert times["total_ms"] == pytest.approx(
        sum(times[k] for k in ("retrieval_ms", "rerank_ms", "generation_ms"))
    )


@pytest.mark.parametrize(
    "error", [httpx.TimeoutException("timeout"), ValueError(), RuntimeError()]
)
def test_fallback(store, settings, error):
    original = store.rank_all(
        REQUEST.question, STAFF, use_version_filter=True, use_bm25=True
    )
    fake = Mock()
    fake.rerank.side_effect = error
    llm = MockLLM()
    _, trace = run_v0(REQUEST, store, llm, settings, fake)
    assert [(h.chunk_id, h.score) for h in trace.retrieved_chunks] == [
        (c.chunk_id, score) for c, score in original[:6]
    ]
    assert "\n[6] " in llm.prompt and "\n[7] " not in llm.prompt
    snapshot = trace.config_snapshot["retrieval"]
    assert snapshot["rerank_fallback"] and snapshot["score_type"] == "rrf_fallback"
    assert (
        trace.token_usage["rerank_input_tokens"] == 0
        and trace.latency_ms["rerank_ms"] > 0
    )


def test_retrieval_only_full_order(store, settings, monkeypatch, tmp_path):
    original = store.rank_all(
        REQUEST.question, STAFF, use_version_filter=True, use_bm25=True
    )
    ids = [c.chunk_id for c, _ in original]
    case = runner.load_cases("dev")[0].model_copy(
        update={"user": STAFF, "question": REQUEST.question, "expected_chunk_ids": ids}
    )
    fake = FakeReranker()
    monkeypatch.setattr(runner, "load_cases", lambda split: [case])
    monkeypatch.setattr(runner, "Settings", lambda: settings)
    monkeypatch.setattr(
        "cxsim_agent.retrieval.vector_store.VectorStore", Mock(return_value=store)
    )
    monkeypatch.setattr(SiliconFlowRerankerClient, "rerank", fake.rerank)
    report = runner.main(
        [
            "--retrieval-only",
            "--bm25",
            "--version-filter",
            "--rerank",
            "--top-k",
            "7",
            "--output-dir",
            str(tmp_path),
        ]
    )
    (row,) = report.results
    assert len(fake.calls) == 1 and fake.calls[0][2] == 10
    expected = [ids[i] for i in ORDER] + ids[10:]
    assert len(expected) > 10
    assert row.gold_chunk_ranks == {key: i for i, key in enumerate(expected, 1)}
    assert [h.chunk_id for h in row.traces[0].retrieved_chunks] == expected[:7]
    assert row.total_tokens == report.avg_total_tokens == 0
    assert row.rerank_input_tokens == report.avg_rerank_tokens == 123
    assert row.rerank_ms == report.p95_rerank_latency_ms > 0


@pytest.mark.parametrize("index", [1, 0, -1, 2, True])
def test_http(settings, monkeypatch, index):
    url = "https://embed.invalid/v1/rerank"
    post = Mock(
        return_value=httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "results": [
                    {"index": 0, "document": None, "relevance_score": 0.02385},
                    {"index": index, "document": None, "relevance_score": 0.8},
                ],
                "meta": {"tokens": {"input_tokens": 28, "output_tokens": 0}},
            },
        )
    )
    monkeypatch.setattr(httpx, "post", post)
    client = SiliconFlowRerankerClient(settings)
    assert client.rerank("q", [], 10) == RerankResult([], [], 0)
    post.assert_not_called()
    if index != 1 or isinstance(index, bool):
        with pytest.raises(ValueError):
            client.rerank("q", ["a", "b"], 10)
        return
    assert client.rerank("q", ["a", "b"], 10) == RerankResult(
        [1, 0], [0.8, 0.02385], 28
    )
    post.assert_called_once_with(
        url,
        headers={"Authorization": "Bearer stub-key"},
        timeout=30.0,
        json={
            "model": "BAAI/bge-reranker-v2-m3",
            "query": "q",
            "documents": ["a", "b"],
            "top_n": 2,
        },
    )


def test_config():
    assert (
        not RetrievalConfig().use_rerank and RetrievalConfig().rerank_candidates == 10
    )
    with pytest.raises(ValidationError):
        RetrievalConfig(use_rerank=True, rerank_candidates=4, top_k=6)


@pytest.mark.parametrize(
    "args",
    [
        ["--no-acl"],
        ["--rerank-candidates", "4", "--top-k", "6"],
        ["--rerank-candidates", "0"],
    ],
)
def test_invalid_cli(monkeypatch, args):
    with pytest.raises(SystemExit) as error:
        runner.main(["--rerank", *args])
    assert error.value.code == 2
    monkeypatch.setattr(
        sys, "argv", ["cxsim", "ask", "--role", "staff", "--rerank", *args, "问题"]
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
