import json
from pathlib import Path
from shutil import copyfile

import pytest

from cxsim_agent.clients import LLMResult
from cxsim_agent.config import Settings
from cxsim_agent.pipelines.v0_naive import REFUSAL, run_v0
from cxsim_agent.retrieval.vector_store import VectorStore
from cxsim_agent.schemas import QueryRequest, UserIdentity


class FakeEmbedder:
    def __init__(self):
        self.calls = 0

    def embed_texts(self, texts):
        self.calls += 1
        return [[1.0, 0.0] if "17nm" in text else [0.6, 0.8] for text in texts]


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return LLMResult("公开资料 [1]", 20, 4, 24)


STAFF = UserIdentity(user_id="u", tenant_id="cxsim", groups=["staff"])
QUESTION = "17nm 代号是什么？"


@pytest.fixture
def store(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for filename in ("DOC-ADM-01.md", "DOC-ADM-04.md", "DOC-SEC-01.md"):
        copyfile(
            Path(__file__).resolve().parents[1] / "data/corpus" / filename,
            corpus / filename,
        )
    db = VectorStore(FakeEmbedder(), "fake", tmp_path / "db")
    assert not db.index_corpus(corpus)
    assert db.embedder.calls == 1
    db.embedder.calls = 0
    return db


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        llm_api_key="stub-llm",
        llm_base_url="https://llm.invalid",
        llm_model_name="stub",
        siliconflow_api_key="stub-embed",
        siliconflow_base_url="https://embed.invalid",
        siliconflow_model_name="fake",
        retrieval={"acl_prefilter": True},
    )


def test_persistent_cache(store, tmp_path):
    corpus = tmp_path / "corpus"
    assert store.index_corpus(corpus)
    assert store.embedder.calls == 0
    reopened = VectorStore(FakeEmbedder(), "fake", tmp_path / "db")
    assert reopened.index_corpus(corpus)
    assert reopened.embedder.calls == 0
    assert not reopened.index_corpus(corpus, force_rebuild=True)
    assert reopened.embedder.calls == 1
    with (corpus / "DOC-ADM-01.md").open("a") as f:
        f.write("\n新资料\n")
    assert not reopened.index_corpus(corpus)
    assert reopened.embedder.calls == 2
    changed = VectorStore(FakeEmbedder(), "other", tmp_path / "db")
    assert not changed.index_corpus(corpus)
    assert changed.embedder.calls == 1


def test_metadata(store):
    assert store.collection.metadata["hnsw:space"] == "cosine"
    row = store.collection.get(ids=["DOC-ADM-01#1"])["metadatas"][0]
    assert row["effective_date_int"] == 20250101 and row["effective_to_int"] == 99991231
    assert {
        "doc_id",
        "title",
        "version",
        "doc_status",
        "policy_id",
        "acl_tenant",
        "visibility",
        "section",
        "location",
    } <= row.keys()


def test_prefilter_before_top_one(store):
    hits, decisions = store.search(QUESTION, STAFF, top_k=1)
    assert len(hits) == 1 and hits[0][0].meta.visibility == "tenant_public"
    assert hits[0][1] == pytest.approx(0.6)
    assert any(not d.allowed and d.doc_id == "DOC-SEC-01" for d in decisions)


def test_unfiltered_control(store):
    hits, _ = store.search(QUESTION, STAFF, top_k=1, acl_prefilter=False)
    assert hits[0][0].meta.doc_id == "DOC-SEC-01"
    assert hits[0][1] == pytest.approx(1.0)


def test_unfiltered_prompt(store, settings):
    settings.retrieval.acl_prefilter = False
    llm = FakeLLM()
    _, trace = run_v0(
        QueryRequest(question=QUESTION, user=STAFF, thread_id="t"), store, llm, settings
    )
    assert "17nm-EUV-RECIPE-W9" in llm.prompts[0]
    assert not trace.config_snapshot["retrieval"]["acl_prefilter"]
    assert trace.retrieved_chunks[0].doc_id == "DOC-SEC-01"


def test_empty_acl_skips_both_apis(store, settings):
    user = STAFF.model_copy(update={"tenant_id": "other"})
    llm = FakeLLM()
    response, trace = run_v0(
        QueryRequest(question=QUESTION, user=user, thread_id="t"), store, llm, settings
    )
    assert response.status == "rejected" and response.answer_text == REFUSAL
    assert not response.citations and trace.internal_reason == "no_evidence"
    assert not trace.retrieved_chunks and not any(
        d.allowed for d in trace.acl_decisions
    )
    assert store.embedder.calls == 0 and not llm.prompts
    assert (
        trace.token_usage["total_tokens"] == 0
        and trace.latency_ms["generation_ms"] == 0
    )


def test_trace_and_public_response(store, settings):
    llm = FakeLLM()
    response, trace = run_v0(
        QueryRequest(question=QUESTION, user=STAFF, thread_id="t"), store, llm, settings
    )
    assert store.embedder.calls == 1 and len(llm.prompts) == 1
    assert "[5]" in llm.prompts[0] and "17nm-EUV-RECIPE-W9" not in llm.prompts[0]
    assert response.status == "answered" and response.request_id == trace.request_id
    assert response.citations[0].doc_id == trace.retrieved_chunks[0].doc_id
    assert set(response.model_dump()) == {
        "request_id",
        "status",
        "answer_text",
        "citations",
        "missing_slots",
    }
    assert "DOC-SEC" not in response.model_dump_json()
    assert trace.route_taken == "v0_naive" and trace.steps == 1
    assert len(trace.retrieved_chunks) == 5 and len(trace.acl_decisions) == len(
        store.chunks
    )
    assert trace.token_usage == {
        "prompt_tokens": 20,
        "completion_tokens": 4,
        "total_tokens": 24,
        "rerank_input_tokens": 0,
    }
    assert set(trace.latency_ms) == {
        "retrieval_ms",
        "rerank_ms",
        "generation_ms",
        "total_ms",
    }
    assert trace.latency_ms["rerank_ms"] == 0
    assert all(ms >= 0 for ms in trace.latency_ms.values())
    snapshot = json.dumps(trace.config_snapshot)
    assert all(
        secret not in snapshot
        for secret in [
            "api_key",
            settings.llm_api_key.get_secret_value(),
            settings.siliconflow_api_key.get_secret_value(),
        ]
    )
    assert trace.config_snapshot["retrieval"]["acl_prefilter"]
    assert not trace.config_snapshot["retrieval"]["use_version_filter"]
