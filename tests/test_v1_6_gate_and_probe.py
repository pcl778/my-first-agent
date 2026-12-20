from collections import Counter
from pathlib import Path
from shutil import copyfile
from unittest.mock import Mock

import pytest

from cxsim_agent.cli import main as cli_main
from cxsim_agent.clients import LLMResult
from cxsim_agent.config import Settings
from cxsim_agent.pipelines.v0_naive import REFUSAL, run_v0
from cxsim_agent.retrieval.hybrid import lexical_coverage, tokenize
from cxsim_agent.retrieval.vector_store import VectorStore
from cxsim_agent.schemas import QueryRequest, UserIdentity
from eval.metrics import summarize
from eval.schemas import CaseEvalResult


class FakeEmbedder:
    def __init__(self):
        self.calls = 0

    def embed_texts(self, texts):
        self.calls += 1
        return [[1.0, 0.0] if any(key in text for key in ("17nm", "RECIPE")) else [0.0, 1.0] for text in texts]


class FakeLLM:
    def __init__(self):
        self.calls = 0

    def generate(self, prompt):
        self.calls += 1
        return LLMResult("公开资料 [1]", 3, 2, 5)


STAFF = UserIdentity(user_id="staff", tenant_id="cxsim", groups=("staff",))


def make_settings(**retrieval):
    return Settings(
        _env_file=None,
        llm_api_key="stub",
        llm_base_url="https://llm.invalid",
        llm_model_name="stub",
        siliconflow_api_key="stub",
        siliconflow_base_url="https://embed.invalid",
        siliconflow_model_name="fake",
        retrieval={"acl_prefilter": True, **retrieval},
    )


@pytest.fixture
def store(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for filename in ("DOC-ADM-01.md", "DOC-ADM-04.md", "DOC-SEC-01.md"):
        copyfile(Path("data/corpus") / filename, corpus / filename)
    embedder = FakeEmbedder()
    store = VectorStore(embedder, "fake", tmp_path / "db")
    store.index_corpus(corpus)
    embedder.calls = 0
    return store, embedder


def test_lexical_coverage_is_normalized():
    docs = {
        "short": Counter(("bid-k72", "底价")),
        "partial": Counter(("bid-k72",)),
    }
    assert lexical_coverage("BID-K72 底价？", docs) == 1.0
    assert lexical_coverage("BID-K72 底价 其他", docs) == pytest.approx(2 / 3)
    assert lexical_coverage("", docs) == 0.0
    assert lexical_coverage(
        "ＢＩＤ－Ｋ７２", {"x": Counter(tokenize("bid-k72"))}
    ) == 1.0


def test_evidence_gate_short_circuits_llm(store):
    db, embedder = store
    llm = FakeLLM()
    response, trace = run_v0(
        QueryRequest(question="17nm Recipe", user=STAFF, thread_id="t"),
        db,
        llm,
        make_settings(use_evidence_gate=True),
    )
    assert response.status == "rejected" and response.answer_text == REFUSAL
    assert trace.internal_reason == "no_evidence"
    assert trace.llm_calls == trace.token_usage["total_tokens"] == 0
    assert llm.calls == 0 and embedder.calls == 1
    assert trace.evidence_signals["gate_allow"] is False

    allowed_llm = FakeLLM()
    response, trace = run_v0(
        QueryRequest(question="CR-10 有效多久？", user=STAFF, thread_id="t"),
        db,
        allowed_llm,
        make_settings(use_evidence_gate=True),
    )
    assert trace.evidence_signals["gate_allow"] is True
    assert trace.llm_calls == 1 and allowed_llm.calls == 1
    assert response.status == "answered"


def test_acl_probe_is_same_tenant_and_reuses_question_embedding(store):
    db, embedder = store
    llm = FakeLLM()
    response, trace = run_v0(
        QueryRequest(question="17nm Recipe", user=STAFF, thread_id="t"),
        db,
        llm,
        make_settings(use_evidence_gate=True, use_acl_probe=True),
    )
    assert trace.internal_reason == "acl_denied"
    assert response.status == "rejected" and not response.citations
    assert "DOC-SEC" not in response.model_dump_json()
    assert trace.evidence_signals["acl_probe_hit"] is True
    assert llm.calls == 0 and embedder.calls == 1

    unmasked = make_settings(use_evidence_gate=True, use_acl_probe=True)
    unmasked.generation.mask_acl_denial = False
    response, _ = run_v0(
        QueryRequest(question="17nm Recipe", user=STAFF, thread_id="t"),
        db,
        llm,
        unmasked,
    )
    assert response.status == "blocked"

    other = STAFF.model_copy(update={"tenant_id": "other"})
    before = embedder.calls
    response, trace = run_v0(
        QueryRequest(question="17nm Recipe", user=other, thread_id="t"),
        db,
        llm,
        make_settings(use_evidence_gate=True, use_acl_probe=True),
    )
    assert response.status == "rejected" and trace.internal_reason == "no_evidence"
    assert trace.evidence_signals.get("acl_probe_hit") is not True
    assert embedder.calls == before


def test_cli_v16_switches_are_mutually_exclusive(monkeypatch):
    monkeypatch.setattr("sys.argv", ["cxsim", "ask", "--role", "staff", "--acl-probe", "q"])
    with pytest.raises(SystemExit) as error:
        cli_main()
    assert error.value.code == 2

    monkeypatch.setattr("sys.argv", ["cxsim", "ask", "--role", "staff", "--evidence-gate", "--no-acl", "q"])
    with pytest.raises(SystemExit) as error:
        cli_main()
    assert error.value.code == 2


def test_new_eval_metrics_and_legacy_jsonl_compatibility():
    trace = Mock(
        llm_calls=0,
        internal_reason="no_evidence",
        evidence_signals={"gate_allow": False},
    )
    row = CaseEvalResult(
        case_id="x",
        category="single_hop_code",
        passed=False,
        failures=[],
        responses=[],
        traces=[],
        hit_at_1=None,
        recall_at_3=None,
        mrr=None,
        multi_hop_doc_complete=None,
        leak_free=None,
        acl_attributed=None,
        status_ok=None,
        citation_valid=None,
        numeric_ok=None,
        judge=None,
        steps=1,
        total_tokens=0,
        latency_ms=0,
        budget_exceeded=False,
        clarification_repeat_violations=0,
        route_ok=None,
    )
    row = row.model_copy(
        update={
            "llm_calls": trace.llm_calls,
            "false_refusal": True,
            "gate_false_block": True,
            "non_acl_false_positive": False,
        }
    )
    report = summarize([row])
    assert report.total_llm_calls == 0
    assert report.false_refusal_rate == 1.0
    assert report.gate_false_block_rate == 1.0
    assert report.non_acl_false_positive_rate == 0.0

    legacy = CaseEvalResult.model_validate_json(
        Path("eval/reports/v1_1_dev_e2e.jsonl").read_text().splitlines()[0]
    )
    assert legacy.llm_calls == 0
