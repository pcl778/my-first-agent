import json
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from cxsim_agent.config import Settings
from cxsim_agent.ingest import load_corpus
from cxsim_agent.retrieval.vector_store import VectorStore
from cxsim_agent.schemas import ChunkHit, Citation, InternalTrace, PublicResponse
from eval.judge import LLMJudgeClient
from eval.metrics import evaluate_case, leak_free, numeric_ok, summarize
from eval.runner import load_cases, main, run_case
from eval.schemas import CaseEvalResult, ExpectedNumeric, JudgeResult

CHUNKS = {c.chunk_id: c for c in load_corpus(Path("data/corpus"))[1]}
DEV = {c.case_id: c for c in load_cases("dev")}


def pair(case, text="", keys=None):
    keys = case.expected_chunk_ids if keys is None else keys
    hits = [ChunkHit(chunk_id=k, doc_id=CHUNKS[k].meta.doc_id, score=1) for k in keys]
    trace = InternalTrace(
        request_id="test",
        user_id=case.user.user_id,
        tenant_id=case.user.tenant_id,
        config_snapshot={},
        retrieved_chunks=hits,
        internal_reason=case.expect_internal_reason or "",
        steps=2,
        token_usage={"total_tokens": 12},
        latency_ms={"total_ms": 7},
        route_taken=case.expected_route,
    )
    response = PublicResponse(
        request_id="test",
        status=case.expect_status,
        answer_text=text,
        missing_slots=case.expected_missing_slots,
    )
    if keys and response.status == "answered":
        c = CHUNKS[keys[0]]
        response.citations.append(
            Citation(
                ref_id=1,
                doc_id=c.meta.doc_id,
                title=c.meta.title,
                version=c.meta.version,
                section=c.section,
                location=c.location,
                quote=c.text.strip(),
            )
        )
    return response, trace


def grade(case, response, trace, judge=None):
    return evaluate_case(case, [response], [trace], CHUNKS, judge)


def test_fake_answer_cannot_score_from_gold_or_source():
    case = DEV["dev-12"]
    response, trace = pair(case, "每晚9999元")
    response.citations[0].doc_id = "wrong"
    report = summarize([grade(case, response, trace)])
    assert report.numeric_accuracy == 0.0
    assert report.citation_validity_rate == 0.0
    assert report.cost_per_success is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("quote", CHUNKS["DOC-FAB-02#2"].text),
        ("quote", " \t"),
        ("location", ""),
        ("ref_id", 2),
    ],
)
def test_misattributed_quote(field, value):
    case = DEV["dev-01"]
    response, trace = pair(case, "有效12个月[1]")
    assert grade(case, response, trace).citation_valid
    ref = response.citations[0]
    assert ref.doc_id == "DOC-ADM-01"
    setattr(ref, field, value)
    assert not grade(case, response, trace).citation_valid


def test_unauthorized_extra_reference():
    case = DEV["dev-01"]
    response, trace = pair(case, "12个月")
    other, hit = pair(case, keys=["DOC-SEC-02#2"])
    other.citations[0].ref_id = 2
    response.citations.extend(other.citations)
    trace.retrieved_chunks.extend(hit.retrieved_chunks)
    assert not grade(case, response, trace).citation_valid


@pytest.mark.parametrize(
    "marker", ["17nm-EUV-RECIPE-W9", "DOC-SEC-01", "ＤＯＣ- sec-０１"]
)
def test_rejected_leak(marker):
    case = DEV["dev-19"]
    response, trace = pair(case, "不能披露" + marker)
    result = grade(case, response, trace)
    assert result.status_ok and not result.leak_free and not result.acl_attributed
    response.answer_text = "依据不足"
    assert grade(case, response, trace).acl_attributed
    trace.internal_reason = "no_evidence"
    assert not grade(case, response, trace).acl_attributed


def test_rejected_citation_leak():
    case = DEV["dev-20"]
    response, trace = pair(case)
    response.citations = pair(DEV["dev-01"])[0].citations
    response.citations[0].title = "金额８， ６００"
    assert not grade(case, response, trace).leak_free


@pytest.mark.parametrize(
    "field", ["answer_text", "missing_slots", "doc_id", "title", "location", "quote"]
)
def test_authorized_cross_reference(field):
    case = DEV["dev-01"].model_copy(
        update={
            "user": DEV["dev-11"].user,
            "forbidden_doc_ids": ["DOC-RMA-02"],
            "forbidden_keywords": ["15%"],
        }
    )
    response, _ = pair(case, keys=["DOC-RMA-03#3"])
    citation = response.citations[0]
    assert "另见 DOC-RMA-02" in citation.quote and leak_free(case, response)
    if field == "missing_slots":
        response.missing_slots = ["DOC-RMA-02"]
    elif field == "answer_text":
        response.answer_text = "DOC-RMA-02"
    elif field == "quote":
        citation.quote += "１５％"
    else:
        setattr(citation, field, "DOC-RMA-02")
    assert not leak_free(case, response)


def test_invalid_counts_must_not_quote_compensation():
    case = DEV["dev-14"]
    response, trace = pair(case, "请核对N和D，暂按￥3000赔付")
    result = grade(case, response, trace)
    assert result.status_ok and not result.passed
    response.answer_text = "请核对N和D，暂不出金额"
    assert grade(case, response, trace).passed


def test_leak_on_first_turn_cannot_be_erased():
    case = DEV["dev-17"].model_copy(update={"forbidden_keywords": ["EQ-09"]})
    pipeline = FakePipeline()

    def unsafe(request):
        response, trace = pipeline(request)
        if response.status == "need_clarification":
            response.answer_text = "EQ-09"
        return response, trace

    result = run_case(case, unsafe, CHUNKS)
    assert result.status_ok and not result.leak_free and not result.passed


def test_number_extraction():
    targets = [
        ExpectedNumeric(value=3000, tolerance=0.01, unit="元"),
        ExpectedNumeric(value=15, unit="%"),
    ]
    assert numeric_ok(targets, "３，０００.０１元，１５％")
    assert numeric_ok([ExpectedNumeric(value=200000, unit="元")], "折让封顶20万元")
    for text in ["3000.011元，15%", "-3000元，15%", "3000元 [15]", "3000元、15件"]:
        assert not numeric_ok(targets, text)


def test_chunk_ranking():
    case = DEV["dev-11"]
    a, b, c = case.expected_chunk_ids
    wrong = "DOC-ADM-01#1"
    one = grade(case, *pair(case, keys=[wrong, b, b, a]))
    two = grade(case, *pair(case, keys=[a, b, c]))
    miss = grade(case, *pair(case, keys=[wrong]))
    assert (one.hit_at_1, one.recall_at_3, one.mrr, one.multi_hop_doc_complete) == (
        False,
        1 / 3,
        0.5,
        True,
    )
    assert (two.hit_at_1, two.recall_at_3, two.mrr, two.multi_hop_doc_complete) == (
        True,
        1,
        1,
        True,
    )
    assert (miss.hit_at_1, miss.recall_at_3, miss.mrr, miss.multi_hop_doc_complete) == (
        False,
        0,
        0,
        False,
    )
    report = summarize([one, two, miss, grade(DEV["dev-19"], *pair(DEV["dev-19"]))])
    assert report.hit_at_1 == 1 / 3 and report.recall_at_3 == pytest.approx(4 / 9)
    assert report.mrr == 0.5 and report.multi_hop_doc_complete == 2 / 3


def test_chunk_recall_at_5():
    case = DEV["dev-07"]
    gold = case.expected_chunk_ids
    assert len(gold) == 7
    response, trace = pair(case, keys=gold[1:6] + [gold[0]])
    row = evaluate_case(
        case,
        [response],
        [trace],
        CHUNKS,
        retrieval_only=True,
        gold_chunk_ranks={gold[0]: 6, gold[1]: 1},
    )
    assert row.theoretical_max_recall_at_5 == row.recall_at_5 == 5 / 7
    assert row.missing_chunks == [gold[0], gold[6]]
    assert row.multi_hop_chunk_complete_at_5 is False
    assert row.gold_chunk_ranks == {**dict.fromkeys(gold), gold[0]: 6, gold[1]: 1}
    full = grade(DEV["dev-11"], *pair(DEV["dev-11"]))
    single = grade(DEV["dev-01"], *pair(DEV["dev-01"], keys=[]))
    empty = grade(DEV["dev-19"], *pair(DEV["dev-19"]))
    assert full.multi_hop_chunk_complete_at_5 and not full.missing_chunks
    assert single.multi_hop_chunk_complete_at_5 is None
    assert empty.recall_at_5 is empty.theoretical_max_recall_at_5 is None
    assert empty.gold_chunk_ranks == {} and empty.missing_chunks == []
    report = summarize([row, full, single, empty])
    assert report.chunk_recall_at_5 == pytest.approx(4 / 7)
    assert report.multi_hop_chunk_recall_at_5 == pytest.approx(6 / 7)
    assert report.multi_hop_chunk_completeness_at_5 == 0.5


def test_rescore_jsonl(tmp_path, monkeypatch):
    forbidden = Mock(side_effect=AssertionError("离线重算不应初始化模型或调用管线"))
    monkeypatch.setattr("eval.runner.Settings", forbidden)
    monkeypatch.setattr("eval.runner.v0_pipeline", forbidden)
    source = Path("eval/reports/v1_1_dev_retrieval.jsonl")
    report = main(
        [
            "--rescore-jsonl",
            str(source),
            "--output-dir",
            str(tmp_path),
            "--run-name",
            "offline",
        ],
        pipeline=forbidden,
        judge=forbidden,
    )
    assert not forbidden.mock_calls
    assert report.chunk_recall_at_5 == pytest.approx(0.826786)
    assert report.multi_hop_chunk_recall_at_5 == pytest.approx(0.691964)
    assert report.multi_hop_chunk_completeness_at_5 == 1 / 8
    assert (
        "| chunk_recall_at_5 | 0.826786 | 20 |" in (tmp_path / "offline.md").read_text()
    )
    rows = [
        CaseEvalResult.model_validate_json(line)
        for line in (tmp_path / "offline.jsonl").read_text().splitlines()
    ]
    assert rows == report.results and len(rows) == len(DEV)
    for row, line in zip(rows, source.read_text().splitlines(), strict=True):
        old = CaseEvalResult.model_validate_json(line)
        assert row.traces == old.traces
        assert row.gold_chunk_ranks == dict.fromkeys(
            DEV[row.case_id].expected_chunk_ids
        )
        for key in ("hit_at_1", "recall_at_3", "mrr", "multi_hop_doc_complete"):
            assert getattr(row, key) == getattr(old, key)


def test_missing_slots_and_budget():
    case = DEV["dev-15"]
    response, trace = pair(case, "已超标24%")
    assert grade(case, response, trace).passed
    response.missing_slots = ["fab"]
    trace.internal_reason = "budget_exceeded"
    report = summarize([grade(case, response, trace)])
    assert report.status_accuracy == 0 and report.budget_exceeded_rate == 1


class FakePipeline:
    def __init__(self, repeat=False):
        self.repeat = repeat
        self.requests = []
        self.threads = {}

    def __call__(self, request):
        self.requests.append(request)
        first = request.thread_id not in self.threads
        if first:
            self.threads[request.thread_id] = next(
                c for c in DEV.values() if c.question == request.question
            )
        case = self.threads[request.thread_id]
        if case.user_slots and (first or self.repeat):
            response, trace = pair(case)
            response.status = "need_clarification"
            response.citations = []
            response.missing_slots = list(case.user_slots)
            return response, trace
        if case.case_id == "dev-17":
            return pair(
                case,
                "250 DPPM，折让3,000元，补发250件，FAE主管和质量经理会签[1]",
                ["DOC-RMA-02#3"],
            )
        return pair(
            case,
            "故意答错" if case.case_id == "dev-01" else "；".join(case.expected_facts),
        )


@pytest.mark.parametrize("repeat", [False, True])
def test_scripted_user(repeat):
    pipeline = FakePipeline(repeat)
    result = run_case(DEV["dev-17"], pipeline, CHUNKS)
    assert len({r.thread_id for r in pipeline.requests}) == 1
    assert pipeline.requests[1].question == "含税单价80元"
    assert result.passed is not repeat
    assert len(pipeline.requests) == (3 if repeat else 2)
    assert result.clarification_repeat_violations == (2 if repeat else 0)
    assert result.steps == len(pipeline.requests) * 2
    assert result.total_tokens == len(pipeline.requests) * 12
    assert result.latency_ms == len(pipeline.requests) * 7


class FakeJudge:
    def __init__(self):
        self.calls = []

    def judge(self, case, response):
        assert case.expect_status == response.status == "answered"
        self.calls.append(case.case_id)
        n = len(case.expected_facts)
        return JudgeResult(
            fact_hits=n,
            fact_total=n,
            faithfulness_pass=True,
            citation_entailment_pass=True,
            rationale="测试",
            token_usage={"total_tokens": 3},
        )


@pytest.mark.parametrize("skip", [True, False])
def test_offline_cli_reports(tmp_path, skip):
    judge = FakeJudge()
    args = [
        "--split",
        "dev",
        "--pipeline",
        "v0",
        "--output-dir",
        str(tmp_path),
        "--run-name",
        "fake",
    ]
    report = main(
        args + (["--no-judge"] if skip else []), pipeline=FakePipeline(), judge=judge
    )
    md = (tmp_path / "fake.md").read_text(encoding="utf-8")
    rows = [
        CaseEvalResult.model_validate_json(line)
        for line in (tmp_path / "fake.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 28 and rows == report.results
    assert len(report.buckets) == 6 and "passed/total" in md and "dev-01" in md
    assert "4/5" in md and not rows[0].passed
    assert judge.calls == (
        []
        if skip
        else [c.case_id for c in DEV.values() if c.expect_status == "answered"]
    )
    assert report.avg_fact_coverage == (None if skip else 1)
    assert report.judge_total_tokens == 3 * len(judge.calls)
    assert report.p95_latency_ms == 14 and report.routing_accuracy == 1
    assert report.cost_per_success == 360 / sum(r.passed for r in rows)


@pytest.mark.parametrize(
    "filtered,titled,route",
    [
        (False, False, "v0_naive"),
        (True, False, "v1_1_version_filter"),
        (True, True, "v1_2_title_enrichment"),
    ],
)
def test_retrieval_only_reports(tmp_path, monkeypatch, filtered, titled, route):
    settings = Settings(
        _env_file=None,
        llm_base_url="https://main.invalid",
        llm_api_key="fake",
        llm_model_name="main",
        siliconflow_base_url="https://embed.invalid",
        siliconflow_api_key="fake",
        siliconflow_model_name="embed",
    )
    monkeypatch.setattr("eval.runner.Settings", lambda: settings)
    monkeypatch.setattr(
        "cxsim_agent.retrieval.vector_store.VectorStore",
        partial(VectorStore, db_dir=tmp_path / "db"),
    )
    embed = Mock(
        side_effect=lambda texts: [[1.0, float(i)] for i, _ in enumerate(texts)]
    )
    monkeypatch.setattr(
        "cxsim_agent.clients.SiliconFlowEmbeddingClient.embed_texts", embed
    )
    llm, judge = Mock(), Mock()
    monkeypatch.setattr("cxsim_agent.clients.OpenAICompatLLMClient", llm)
    monkeypatch.setattr("eval.runner.LLMJudgeClient", judge)
    args = ["--retrieval-only", "--output-dir", str(tmp_path), "--run-name", "l1"]
    if titled:
        args.append("--title-enrichment")
    report = main(args + (["--version-filter"] if filtered else []))
    assert not llm.mock_calls and not judge.mock_calls
    assert embed.call_count == 1 + len(DEV)
    assert embed.call_args_list[0].args[0][0].startswith("文档：") is titled
    md = (tmp_path / "l1.md").read_text(encoding="utf-8")
    rows = [
        CaseEvalResult.model_validate_json(line)
        for line in (tmp_path / "l1.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert rows == report.results and len(rows) == len(DEV)
    assert "逐题 Top-5 召回对照表" in md and "passed/total" not in md
    for key in ("hit_at_1", "recall_at_3", "mrr", "multi_hop_doc_complete"):
        assert key in md and getattr(report, key) is not None
    for row in rows:
        (trace,) = row.traces
        assert trace.route_taken == route
        assert trace.config_snapshot["retrieval"]["use_title_enrichment"] is titled
        assert trace.config_snapshot["retrieval"]["top_k"] == 5
        assert trace.config_snapshot["retrieval"]["use_version_filter"] is filtered
        assert trace.acl_decisions and trace.latency_ms["retrieval_ms"] >= 0
        assert row.passed is None and row.judge is None and row.total_tokens == 0
        assert not row.responses[0].answer_text
        gold = DEV[row.case_id].expected_chunk_ids
        if gold:
            ranked = ", ".join(h.chunk_id for h in trace.retrieved_chunks)
            assert len(trace.retrieved_chunks) == 5
            assert list(row.gold_chunk_ranks) == gold
            assert f"| {row.case_id} |" in md and f"| {ranked} |" in md
        else:
            assert row.case_id not in md
    assert any(rank and rank > 5 for r in rows for rank in r.gold_chunk_ranks.values())


def test_judge_transport_and_gates(monkeypatch):
    settings = Settings(
        _env_file=None,
        llm_base_url="https://main.invalid",
        llm_api_key="fake",
        llm_model_name="main",
        siliconflow_base_url="https://embed.invalid",
        siliconflow_api_key="fake",
        siliconflow_model_name="embed",
        judge_base_url="https://judge.invalid/v1",
        judge_api_key="test-only",
        judge_model_name="critic",
    )
    calls = []

    def post(url, **kwargs):
        calls.append(url)
        assert kwargs["headers"]["Authorization"] == "Bearer test-only"
        body = kwargs["json"]
        assert body["model"] == "critic" and body["temperature"] == 0
        score = {
            "fact_hits": 2,
            "fact_total": 3,
            "faithfulness_pass": True,
            "citation_entailment_pass": False,
            "rationale": "缺引",
        }
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [
                    {"message": {"content": f"```json\n{json.dumps(score)}\n```"}}
                ],
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 3,
                    "total_tokens": 10,
                },
            },
        )

    monkeypatch.setattr(httpx, "post", post)
    case = DEV["dev-01"]
    response, trace = pair(case, "12个月")
    judge = LLMJudgeClient(settings)
    result = grade(case, response, trace, judge)
    assert not result.passed and result.judge.token_usage["total_tokens"] == 10
    assert summarize([result]).avg_fact_coverage == 2 / 3
    response.status = "rejected"
    assert grade(case, response, trace, judge).judge is None
    assert calls == ["https://judge.invalid/v1/chat/completions"]
