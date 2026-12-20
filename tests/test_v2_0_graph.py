from pathlib import Path
from shutil import copyfile

import httpx
import pytest

from cxsim_agent.cli import main as cli_main
from cxsim_agent.clients import ChatResult, LLMResult, OpenAICompatLLMClient
from cxsim_agent.config import Settings
from cxsim_agent.pipelines.v0_naive import REFUSAL
from cxsim_agent.pipelines.v2_graph import AgentState, build_v2_graph, run_v2
from cxsim_agent.retrieval.vector_store import VectorStore
from cxsim_agent.schemas import QueryRequest, UserIdentity
from eval.runner import main as eval_main


class FakeEmbedder:
    def __init__(self):
        self.calls = 0

    def embed_texts(self, texts):
        self.calls += 1
        return [[1.0, 0.0] if any(k in text for k in ("17nm", "RECIPE")) else [0.0, 1.0] for text in texts]


class FakeLLM:
    def __init__(self, text="公开资料 [1]"):
        self.text = text
        self.calls = 0

    def generate(self, prompt):
        self.calls += 1
        return LLMResult(self.text, 3, 2, 5)


STAFF = UserIdentity(user_id="staff", tenant_id="cxsim", groups=("staff",))


def settings(**retrieval):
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
    db = VectorStore(embedder, "fake", tmp_path / "db")
    db.index_corpus(corpus)
    embedder.calls = 0
    return db, embedder


def request(question="CR-10 有效多久？"):
    return QueryRequest(question=question, user=STAFF, thread_id="t")


def test_v2_answer_path_is_isolated_and_local(store):
    db, embedder = store
    response, trace = run_v2(request(), db, FakeLLM("结论二 [2]，结论一 [1]，再引 [1]"), settings())
    assert trace.node_trace == ["retrieve", "evidence_gate", "agent_step", "finalize"]
    assert trace.route_taken == "v2_0_graph"
    assert trace.steps == trace.llm_calls == 1
    assert response.status == "answered"
    assert [c.ref_id for c in response.citations] == [1, 2]
    assert response.citations[0].doc_id == trace.retrieved_chunks[0].doc_id
    assert response.citations[0].quote == db.chunks[trace.retrieved_chunks[0].chunk_id].text.strip()
    assert set(response.model_dump()) == {"request_id", "status", "answer_text", "citations", "missing_slots"}
    assert "DOC-SEC" not in response.model_dump_json()
    assert embedder.calls == 1


def test_v2_cross_tenant_skips_all_apis(store):
    db, embedder = store
    other = UserIdentity(user_id="u", tenant_id="other", groups=("staff",))
    llm = FakeLLM()
    response, trace = run_v2(
        QueryRequest(question="17nm Recipe", user=other, thread_id="t"),
        db,
        llm,
        settings(use_evidence_gate=True, use_acl_probe=True),
    )
    assert response.status == "rejected" and not response.citations
    assert trace.internal_reason == "no_evidence"
    assert trace.llm_calls == 0 and llm.calls == 0 and embedder.calls == 0


def test_v2_gate_rejects_and_reuses_q_vec_for_probe(store):
    db, embedder = store
    response, trace = run_v2(
        request("17nm Recipe"), db, FakeLLM(), settings(use_evidence_gate=True, use_acl_probe=True)
    )
    assert "post_reject_audit" in trace.node_trace
    assert trace.llm_calls == 0
    assert trace.evidence_signals["probe_source"] == "gate_rejected"
    assert trace.internal_reason == "acl_denied"
    assert response.status == "rejected"
    assert embedder.calls == 1

    unmasked = settings(use_evidence_gate=True, use_acl_probe=True)
    unmasked.generation.mask_acl_denial = False
    response, _ = run_v2(request("17nm Recipe"), db, FakeLLM(), unmasked)
    assert response.status == "blocked"


def test_v2_llm_rejection_runs_post_audit_without_leak(store, monkeypatch):
    db, embedder = store
    original = db.search_with_signals

    def authorized_gate(*args, **kwargs):
        hits, decisions, signals, q_vec = original(*args, **kwargs)
        return hits, decisions, type(signals)(auth_max_cosine=0.9, auth_max_coverage=0.9), q_vec

    monkeypatch.setattr(db, "search_with_signals", authorized_gate)
    monkeypatch.setattr(
        db,
        "probe_denied",
        lambda *args, **kwargs: {"denied_max_cosine": 1.1, "denied_max_coverage": 0.9},
    )
    response, trace = run_v2(
        request("CR-10 有效多久？"), db, FakeLLM(REFUSAL),
        settings(use_evidence_gate=True, use_acl_probe=True),
    )
    assert trace.node_trace == ["retrieve", "evidence_gate", "agent_step", "post_reject_audit", "finalize"]
    assert trace.llm_calls == 1
    assert trace.internal_reason == "acl_denied"
    assert trace.evidence_signals["probe_source"] == "llm_rejected"
    assert not response.citations and "DOC-SEC" not in response.model_dump_json()
    assert embedder.calls == 1


def test_v2_llm_rejection_weak_probe_is_not_acl_denial(store, monkeypatch):
    db, embedder = store
    original = db.search_with_signals

    def authorized_gate(*args, **kwargs):
        hits, decisions, signals, q_vec = original(*args, **kwargs)
        return hits, decisions, type(signals)(auth_max_cosine=0.8, auth_max_coverage=0.8), q_vec

    monkeypatch.setattr(db, "search_with_signals", authorized_gate)
    monkeypatch.setattr(
        db,
        "probe_denied",
        lambda *args, **kwargs: {"denied_max_cosine": 0.5, "denied_max_coverage": 0.1},
    )
    _, trace = run_v2(
        request(), db, FakeLLM(REFUSAL), settings(use_evidence_gate=True, use_acl_probe=True)
    )
    assert trace.internal_reason == "no_evidence"
    assert trace.evidence_signals["acl_probe_hit"] is False
    assert trace.evidence_signals["probe_source"] == "llm_rejected"
    assert embedder.calls == 1


def test_v2_budget_max_steps_and_retrieval_only(store):
    db, _ = store
    limited = settings()
    limited.agent.token_budget = 1
    response, trace = run_v2(request(), db, FakeLLM(), limited)
    assert response.status == "rejected"
    assert trace.internal_reason == "budget_exceeded"
    assert not response.citations and response.answer_text == REFUSAL

    step_limited = settings()
    step_limited.agent.max_steps = 1
    llm = FakeLLM()
    graph = build_v2_graph(db, llm, step_limited)
    out = graph.invoke(
        AgentState(
            request=request(),
            request_id="req-step-cap",
            steps=1,
            llm_calls=0,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            reasoning_tokens=0,
            node_trace=[],
            tool_calls=[],
            status="rejected",
            answer_text=REFUSAL,
            citations=[],
            internal_reason="",
            retrieval_ms=0.0,
            generation_ms=0.0,
            audit_ms=0.0,
            started_at=0.0,
        )
    )
    assert out["trace"].internal_reason == "budget_exceeded"
    assert out["response"].status == "rejected" and llm.calls == 0

    response, trace = run_v2(request(), db, None, settings())
    assert trace.node_trace == ["retrieve", "evidence_gate", "finalize"]
    assert trace.llm_calls == 0
    assert set(response.model_dump()) == {"request_id", "status", "answer_text", "citations", "missing_slots"}


def test_chat_tool_calls_and_validation(monkeypatch):
    captured = {}

    def fake_post(url, **kwargs):
        captured.update(kwargs)
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [{
                            "id": "c1",
                            "function": {"name": "lookup", "arguments": '{"x": 1}'},
                        }],
                    },
                }],
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 3,
                    "total_tokens": 5,
                    "completion_tokens_details": {"reasoning_tokens": 1},
                },
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    client = OpenAICompatLLMClient(settings())
    result = client.chat([{"role": "user", "content": "q"}], tools=[{"type": "function"}])
    assert isinstance(result, ChatResult)
    assert result.text == "" and result.tool_calls[0].arguments == {"x": 1}
    assert result.reasoning_tokens == 1 and captured["json"]["tool_choice"] == "auto"

    def invalid_post(url, **kwargs):
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"choices": [{"message": {"content": "", "tool_calls": [{"id": "x", "function": {"name": "f", "arguments": "[]"}}]}}], "usage": {}},
        )

    monkeypatch.setattr(httpx, "post", invalid_post)
    with pytest.raises(ValueError, match="JSON object"):
        client.chat([])

    def malformed_post(url, **kwargs):
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"choices": [{"message": {"content": "", "tool_calls": [{"id": "x", "function": {"name": "f", "arguments": "{"}}]}}], "usage": {}},
        )

    monkeypatch.setattr(httpx, "post", malformed_post)
    with pytest.raises(ValueError, match="合法 JSON"):
        client.chat([])

    def stop_post(url, **kwargs):
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": " 答案 ", "tool_calls": None}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
            },
        )

    monkeypatch.setattr(httpx, "post", stop_post)
    stop_res = client.chat([{"role": "user", "content": "q"}])
    assert stop_res.finish_reason == "stop" and stop_res.tool_calls == () and stop_res.text == " 答案 "


def test_v2_legacy_dev_jsonl_rescore_compatible(tmp_path):
    report = eval_main([
        "--rescore-jsonl", "eval/reports/v1_6_b_probe_k6_dev_e2e.jsonl",
        "--no-judge", "--output-dir", str(tmp_path), "--run-name", "rescore-v20",
    ])
    assert report.overall_passed == 20 and report.overall_total == 28


def test_cli_and_eval_v2_mutual_exclusions(monkeypatch):
    monkeypatch.setattr("sys.argv", ["cxsim", "ask", "--role", "staff", "--pipeline", "v2", "--no-acl", "q"])
    with pytest.raises(SystemExit) as error:
        cli_main()
    assert error.value.code == 2
    with pytest.raises(SystemExit) as error:
        eval_main(["--pipeline", "v2", "--rerank"])
    assert error.value.code == 2
    with pytest.raises(SystemExit) as error:
        eval_main(["--pipeline", "v2", "--citation-check"])
    assert error.value.code == 2
