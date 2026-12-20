import json
from datetime import date
from unittest.mock import Mock

import pytest

from cxsim_agent.clients import LLMResult
from cxsim_agent.config import Settings
from cxsim_agent.generation.citations import (
    ClaimItem,
    EvidenceQuote,
    LiteClaimItem,
    LiteStructuredAnswerPayload,
    StructuredAnswerPayload,
    conservative_normalize,
    parse_lite_structured_payload,
    parse_structured_payload,
    validate_and_render,
    validate_and_render_lite,
)
from cxsim_agent.pipelines.v0_naive import REFUSAL, run_v0
from cxsim_agent.schemas import DocumentChunk, DocumentMeta, QueryRequest, UserIdentity
from eval.metrics import citation_valid
from eval.runner import main as eval_main

USER = UserIdentity(user_id="u", tenant_id="t", groups=("staff",))


def make_chunk(doc_id: str, text: str, *, restricted=False, metadata=True):
    meta = DocumentMeta(
        doc_id=doc_id if metadata else " ",
        title=f"Title {doc_id}" if metadata else " ",
        version="v1" if metadata else " ",
        doc_status="active",
        policy_id="p",
        effective_date=date(2025, 1, 1),
        acl_tenant="t",
        visibility="restricted" if restricted else "tenant_public",
        acl_groups=("other",) if restricted else (),
    )
    return DocumentChunk(
        chunk_id=f"{doc_id}#1", meta=meta, section="Section", location="1", text=text
    )


def hits():
    return [
        (make_chunk("DOC-1", "第一段原文，包含甲乙丙。\n第二行。"), 1.0),
        (make_chunk("DOC-2", "第二份资料的连续原文。"), 0.9),
    ]


def answer_payload(*claims):
    return StructuredAnswerPayload(status="answered", claims=list(claims))


def test_render_is_deterministic_and_citation_valid():
    chunks = hits()
    payload = answer_payload(
        ClaimItem(
            statement="结论甲",
            evidence=[EvidenceQuote(ref_id=2, quote="第二份资料的连续原文"), EvidenceQuote(ref_id=1, quote="第一段原文")],
        ),
        ClaimItem(
            statement="结论乙 [1]",
            evidence=[EvidenceQuote(ref_id=1, quote="第一段原文"), EvidenceQuote(ref_id=1, quote="第一段原文")],
        ),
    )
    ok, errors, text, citations = validate_and_render(payload, chunks, USER)
    assert ok and not errors
    assert text == "- 结论甲 [1][2]\n- 结论乙 [1]"
    assert [(c.ref_id, c.doc_id) for c in citations] == [(1, "DOC-1"), (2, "DOC-2")]
    trace = Mock(retrieved_chunks=[])
    trace.retrieved_chunks = [
        Mock(chunk_id=chunk.chunk_id, doc_id=chunk.meta.doc_id) for chunk, _ in chunks
    ]
    case = Mock(expected_doc_ids=["DOC-1", "DOC-2"], user=USER)
    response = Mock(citations=citations)
    assert citation_valid(case, response, trace, {c.chunk_id: c for c, _ in chunks})


@pytest.mark.parametrize(
    "raw",
    [
        '{"status":"maybe","claims":[]}',
        '{"status":"answered","claims":[],"doc_id":"x"}',
        '{"status":"answered","claims":[{"statement":"x","evidence":[{"ref_id":0,"quote":"第一段原文"}]}]}',
        '{"status":"answered","claims":[{"statement":"x","evidence":[{"ref_id":true,"quote":"第一段原文"}]}]}',
        '{bad json}',
    ],
)
def test_parser_rejects_non_strict_outputs(raw):
    payload, errors = parse_structured_payload(raw)
    assert payload is None and errors


def test_code_fence_and_normalization():
    for raw in (
        '```json\n{"status":"rejected","claims":[]}\n```',
        '```JSON  \r\n{"status":"rejected","claims":[]}\r\n```',
    ):
        payload, errors = parse_structured_payload(raw)
        assert payload and not errors
    bad_payload, bad_errors = parse_structured_payload(
        '```json\n说明：{"status":"rejected","claims":[]}\n```'
    )
    assert bad_payload is None and bad_errors
    assert conservative_normalize("Ａ  B\r\n\r\n C，") == "a b\nc,"


@pytest.mark.parametrize(
    "payload",
    [
        answer_payload(ClaimItem(statement="x [99]", evidence=[EvidenceQuote(ref_id=1, quote="第一段原文")])),
        answer_payload(ClaimItem(statement="x", evidence=[EvidenceQuote.model_construct(ref_id=0, quote="第一段原文")])),
        answer_payload(ClaimItem(statement="x", evidence=[EvidenceQuote.model_construct(ref_id=99, quote="第一段原文")])),
        answer_payload(ClaimItem(statement="x", evidence=[EvidenceQuote.model_construct(ref_id=True, quote="第一段原文")])),
        answer_payload(ClaimItem(statement="", evidence=[EvidenceQuote(ref_id=1, quote="第一段原文")])),
        answer_payload(ClaimItem(statement="[1]", evidence=[EvidenceQuote(ref_id=1, quote="第一段原文")])),
        answer_payload(ClaimItem(statement="x", evidence=[])),
        answer_payload(ClaimItem(statement="x", evidence=[EvidenceQuote(ref_id=1, quote="第一" )])),
        answer_payload(ClaimItem(statement="x", evidence=[EvidenceQuote(ref_id=1, quote="第一段原文，包含甲乙丙。第二行。")])),
        answer_payload(ClaimItem(statement="x", evidence=[EvidenceQuote(ref_id=1, quote="第一段原文包含甲乙丙")])),
        answer_payload(ClaimItem(statement="x", evidence=[EvidenceQuote(ref_id=1, quote="第一段原文。第二份资料")])),
        StructuredAnswerPayload(status="answered", claims=[]),
        StructuredAnswerPayload(
            status="rejected",
            claims=[ClaimItem(statement="x", evidence=[EvidenceQuote(ref_id=1, quote="第一段原文")])],
        ),
    ],
)
def test_validator_rejects_cheat_cases(payload):
    ok, errors, text, citations = validate_and_render(payload, hits(), USER)
    assert not ok and errors and text == "" and citations == []


def test_validator_rejects_wrong_slice_acl_and_metadata():
    first_chunk = hits()[0][0]
    cases = [
        (make_chunk("DOC-2", "第二片原文"), first_chunk.text[:6], "连续原文"),
        (make_chunk("DOC-1", "公开原文内容"), "公开原文内容", None),
        (make_chunk("DOC-1", "公开原文内容", restricted=True), "公开原文内容", "无权访问"),
        (make_chunk("DOC-1", "公开原文内容", metadata=False), "公开原文内容", "元数据"),
    ]
    for chunk, quote, expected_err in cases:
        injected = [(first_chunk, 1.0), (chunk, 0.9)]
        payload = answer_payload(
            ClaimItem(statement="x", evidence=[EvidenceQuote(ref_id=2, quote=quote)])
        )
        ok, errors, _, _ = validate_and_render(payload, injected, USER)
        if expected_err is None:
            assert ok and not errors
        else:
            assert not ok and any(expected_err in err for err in errors)


class FakeLLM:
    def __init__(self, texts):
        self.texts = iter(texts)
        self.prompts = []
        self.calls = 0

    def generate(self, prompt):
        self.prompts.append(prompt)
        self.calls += 1
        text = next(self.texts)
        return LLMResult(text, 10, 4, 14)


def settings():
    return Settings(
        _env_file=None,
        llm_api_key="stub",
        llm_base_url="https://invalid",
        llm_model_name="stub",
        siliconflow_api_key="stub",
        siliconflow_base_url="https://invalid",
        siliconflow_model_name="fake",
        retrieval={"acl_prefilter": True},
        generation={"use_citation_check": True, "citation_max_retries": 1},
    )


def run_fake(llm):
    store = Mock()
    store.search.return_value = (hits(), [])
    request = QueryRequest(question="问题", user=USER, thread_id="t")
    return run_v0(request, store, llm, settings())


def test_retry_success_accumulates_and_prompt_explains_failure():
    llm = FakeLLM([
        "解释文字",
        json.dumps({"status": "answered", "claims": [{"statement": "结论", "evidence": [{"ref_id": 1, "quote": "第一段原文"}]}]}, ensure_ascii=False),
    ])
    response, trace = run_fake(llm)
    assert response.status == "answered"
    assert trace.citation_retries == 1 and trace.llm_calls == 2
    assert trace.token_usage["prompt_tokens"] == 20
    assert trace.token_usage["completion_tokens"] == 8
    assert "失败原因" in llm.prompts[1]


def test_retry_failure_downgrades_without_model_text_and_rejection_is_clean():
    llm = FakeLLM(["模型秘密原文", "仍然不是 JSON"])
    response, trace = run_fake(llm)
    assert response.status == "rejected" and response.answer_text == REFUSAL
    assert response.citations == [] and trace.internal_reason == "citation_check_failed"
    assert trace.citation_downgraded and "模型秘密原文" not in response.model_dump_json()

    rejected = FakeLLM(['{"status":"rejected","claims":[]}'])
    response, trace = run_fake(rejected)
    assert response.status == "rejected" and response.answer_text == REFUSAL
    assert trace.citation_retries == 0 and not trace.citation_downgraded
    assert trace.internal_reason == "no_evidence"


def test_cli_and_runner_reject_citation_with_no_acl(monkeypatch):
    from cxsim_agent.cli import main as cli_main

    monkeypatch.setattr("sys.argv", ["cxsim", "ask", "--role", "staff", "--citation-check", "--no-acl", "q"])
    with pytest.raises(SystemExit) as cli_error:
        cli_main()
    assert cli_error.value.code == 2
    with pytest.raises(SystemExit) as runner_error:
        eval_main(["--citation-check", "--no-acl", "--no-judge"])
    assert runner_error.value.code == 2


def test_legacy_dev_jsonl_rescore_is_offline_compatible(tmp_path):
    e2e = eval_main([
        "--rescore-jsonl", "eval/reports/v1_1_dev_e2e.jsonl", "--no-judge",
        "--output-dir", str(tmp_path), "--run-name", "rescore-v17-e2e",
    ])
    assert e2e.avg_completion_tokens >= 0
    assert e2e.total_citation_retries == 0
    assert e2e.citation_downgrade_rate == 0.0
    assert sum(r.false_refusal is not None for r in e2e.results) == 20
    assert sum(r.non_acl_false_positive is not None for r in e2e.results) == 24
    ret = eval_main([
        "--rescore-jsonl", "eval/reports/v1_1_dev_retrieval.jsonl", "--no-judge",
        "--output-dir", str(tmp_path), "--run-name", "rescore-v17-ret",
    ])
    assert ret.false_refusal_rate is None
    assert ret.gate_false_block_rate is None
    assert ret.non_acl_false_positive_rate is None
    assert ret.citation_downgrade_rate is None


def test_lite_render_full_chunk_quote_and_unanswered_note():
    chunks = hits()
    payload = LiteStructuredAnswerPayload(
        status="answered",
        claims=[
            LiteClaimItem(statement="结论甲", ref_ids=[2, 1, 2]),
            LiteClaimItem(statement="结论乙 [1]", ref_ids=[1]),
        ],
        unanswered_note="关于折让比例：当前可访问的资料不足以回答该问题。",
    )
    ok, errors, text, citations = validate_and_render_lite(payload, chunks, USER)
    assert ok and not errors
    assert text == (
        "- 结论甲 [1][2]\n"
        "- 结论乙 [1]\n"
        "- 关于折让比例：当前可访问的资料不足以回答该问题。"
    )
    assert [(c.ref_id, c.doc_id, c.quote) for c in citations] == [
        (1, "DOC-1", chunks[0][0].text.strip()),
        (2, "DOC-2", chunks[1][0].text.strip()),
    ]
    trace = Mock(
        retrieved_chunks=[
            Mock(chunk_id=chunk.chunk_id, doc_id=chunk.meta.doc_id)
            for chunk, _ in chunks
        ]
    )
    case = Mock(expected_doc_ids=["DOC-1", "DOC-2"], user=USER)
    assert citation_valid(
        case, Mock(citations=citations), trace, {c.chunk_id: c for c, _ in chunks}
    )


@pytest.mark.parametrize(
    "raw",
    [
        '{"status":"answered","claims":[{"statement":"x","ref_ids":[1],"quote":"偷塞"}],"unanswered_note":""}',
        '{"status":"answered","claims":[{"statement":"x","ref_ids":[true]}],"unanswered_note":""}',
        '说明 {"status":"rejected","claims":[],"unanswered_note":""}',
    ],
)
def test_lite_parser_rejects_extra_or_bad_fields(raw):
    payload, errors = parse_lite_structured_payload(raw)
    assert payload is None and errors


@pytest.mark.parametrize(
    "payload",
    [
        LiteStructuredAnswerPayload(status="answered", claims=[], unanswered_note="仅说明"),
        LiteStructuredAnswerPayload(status="rejected", claims=[], unanswered_note="夹带自由文本"),
        LiteStructuredAnswerPayload(
            status="answered",
            claims=[LiteClaimItem(statement="结论", ref_ids=[1])],
            unanswered_note="超长说明" * 25,
        ),
        LiteStructuredAnswerPayload(
            status="answered",
            claims=[LiteClaimItem(statement="结论", ref_ids=[1])],
            unanswered_note="第一行\n第二行",
        ),
        LiteStructuredAnswerPayload(
            status="answered",
            claims=[LiteClaimItem(statement="结论", ref_ids=[1])],
            unanswered_note="资料未载明 [1]",
        ),
        LiteStructuredAnswerPayload(
            status="answered",
            claims=[LiteClaimItem(statement="结论 [99]", ref_ids=[1])],
        ),
        LiteStructuredAnswerPayload(
            status="answered",
            claims=[LiteClaimItem(statement="结论", ref_ids=[])],
        ),
        LiteStructuredAnswerPayload(
            status="answered",
            claims=[LiteClaimItem(statement="结论", ref_ids=[99])],
        ),
    ],
)
def test_lite_validator_blocks_unanswered_note_backdoors_and_bad_refs(payload):
    ok, errors, text, citations = validate_and_render_lite(payload, hits(), USER)
    assert not ok and errors and text == "" and citations == []


def test_lite_validator_enforces_acl_and_metadata():
    first_chunk = hits()[0][0]
    for chunk, expected_err in (
        (make_chunk("DOC-1", "公开原文内容", restricted=True), "无权访问"),
        (make_chunk("DOC-1", "公开原文内容", metadata=False), "元数据"),
    ):
        payload = LiteStructuredAnswerPayload(
            status="answered",
            claims=[LiteClaimItem(statement="结论", ref_ids=[2])],
        )
        ok, errors, _, _ = validate_and_render_lite(
            payload, [(first_chunk, 1.0), (chunk, 0.9)], USER
        )
        assert not ok and any(expected_err in err for err in errors)


def test_lite_pipeline_route_retry_and_downgrade():
    cfg = settings()
    cfg.generation.citation_mode = "lite"
    store = Mock()
    store.search.return_value = (hits(), [])
    req = QueryRequest(question="问题", user=USER, thread_id="t")

    llm_ok = FakeLLM([
        '{"status":"answered","claims":[{"statement":"x","ref_ids":[99]}],"unanswered_note":""}',
        '{"status":"answered","claims":[{"statement":"结论","ref_ids":[1]}],"unanswered_note":""}',
    ])
    resp, trace = run_v0(req, store, llm_ok, cfg)
    assert resp.status == "answered"
    assert resp.answer_text == "结论 [1]"
    assert resp.citations[0].quote == hits()[0][0].text.strip()
    assert trace.route_taken == "v1_7_lite_citation_check"
    assert trace.config_snapshot["generation"]["citation_mode"] == "lite"
    assert trace.citation_retries == 1 and trace.llm_calls == 2
    assert not trace.citation_downgraded

    llm_fail = FakeLLM(["自由文本", "还是自由文本"])
    resp2, trace2 = run_v0(req, store, llm_fail, cfg)
    assert resp2.status == "rejected" and resp2.answer_text == REFUSAL
    assert resp2.citations == [] and trace2.citation_downgraded
    assert trace2.internal_reason == "citation_check_failed"
