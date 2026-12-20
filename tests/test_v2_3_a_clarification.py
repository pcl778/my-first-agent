import pytest

from cxsim_agent.cli import main as cli_main
from cxsim_agent.clients import ChatResult, ToolCall
from cxsim_agent.config import Settings
from cxsim_agent.pipelines.v0_naive import REFUSAL
from cxsim_agent.pipelines.v2_graph import run_v2
from cxsim_agent.schemas import DocumentChunk, DocumentMeta, QueryRequest, UserIdentity
from cxsim_agent.tools.clarification import (
    STANDARD_SLOTS,
    validate_clarification_args,
    validate_escalation_args,
)
from eval.runner import main as eval_main


class FakeStore:
    def __init__(self):
        meta = DocumentMeta(
            doc_id="DOC-FAB-03", title="套刻规则", version="v1", doc_status="active",
            policy_id="fab", effective_date="2025-01-01", acl_tenant="cxsim",
            visibility="tenant_public",
        )
        self.chunk = DocumentChunk(
            chunk_id="DOC-FAB-03#1", meta=meta, section="§1", location="1",
            text="超标比例 r = 24%。缺少片型时需核对。未列城市转人工核定。",
        )

    def search_with_signals(self, *args, **kwargs):
        return ([(self.chunk, 1.0)], [], type("Signals", (), {
            "auth_max_cosine": 1.0, "auth_max_coverage": 1.0,
        })(), [[1.0]])

    def fetch_chunks_by_doc_ids(self, *args, **kwargs):
        return [], []


class FakeLLM:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def chat(self, messages, tools=None, tool_choice=None):
        self.calls.append((messages, tools, tool_choice))
        return self.results.pop(0)


def result(text="", calls=()):
    return ChatResult(text, tuple(calls), "tool_calls" if calls else "stop", 3, 2, 5, 0)


def request(question="题目"):
    return QueryRequest(
        question=question,
        user=UserIdentity(user_id="u", tenant_id="cxsim", groups=("staff",)),
        thread_id="t",
    )


def settings(**agent):
    return Settings(
        _env_file=None, llm_api_key="stub", llm_base_url="https://invalid",
        llm_model_name="stub", siliconflow_api_key="stub", siliconflow_base_url="https://invalid",
        siliconflow_model_name="stub", retrieval={"top_k": 1},
        agent={"use_clarification": True, "max_steps": 3, "max_context_chunks": 10, **agent},
    )


def call(name, arguments, call_id="c"):
    return ToolCall(call_id, name, arguments, "{}")


def test_single_turn_clarification_is_terminal_and_backfills_local_citation():
    llm = FakeLLM([result("", [call("request_clarification", {
        "missing_slots": ["wafer_type"], "message": "已确认超标比例为 24% [1]，请补充晶圆片型。",
    })])])
    response, trace = run_v2(
        request("6.2nm 异常等级"),
        FakeStore(),
        llm,
        settings(use_multi_step=True, multi_step_mode="citation_hop"),
    )
    assert trace.node_trace == ["retrieve", "evidence_gate", "expand_references", "agent_step", "tool_exec", "finalize"]
    assert trace.steps == trace.llm_calls == 1
    assert response.status == "need_clarification"
    assert response.missing_slots == ["wafer_type"]
    assert response.citations[0].doc_id == "DOC-FAB-03"
    assert trace.clarification_turns == 1
    assert trace.route_taken == "v2_3_a_clarification"

    # 未开 use_multi_step 时不经过 expand_references（保持开关正交）
    llm_single = FakeLLM([result("", [call("request_clarification", {
        "missing_slots": ["wafer_type"], "message": "请补充晶圆片型 [1]。",
    })])])
    _, trace_single = run_v2(request("6.2nm 异常等级"), FakeStore(), llm_single, settings())
    assert trace_single.node_trace == ["retrieve", "evidence_gate", "agent_step", "tool_exec", "finalize"]


def test_single_turn_normalizes_n_and_d_without_amount():
    llm = FakeLLM([result("", [call("request_clarification", {
        "missing_slots": ["n", "D"], "message": "请核对同批出货总数和 FA 确认不良数量 [1]。",
    })])])
    response, trace = run_v2(request("RMA 输入校验"), FakeStore(), llm, settings())
    assert response.status == "need_clarification"
    assert response.missing_slots == ["N", "D"]
    assert not any(char.isdigit() for char in response.answer_text.replace("[1]", ""))
    assert trace.steps == 1


def test_single_turn_escalation_is_terminal():
    llm = FakeLLM([result("", [call("escalate_to_human", {
        "reason": "city_not_listed", "message": "制度规定未列城市转人工核定 [1]，不能自动归类或默认定档。",
    })])])
    response, trace = run_v2(request("未列城市住宿标准"), FakeStore(), llm, settings())
    assert response.status == "escalated"
    assert response.missing_slots == []
    assert trace.internal_reason == "escalated"
    assert trace.steps == 1
    assert response.citations[0].doc_id == "DOC-FAB-03"


@pytest.mark.parametrize("arguments", [
    {"missing_slots": [], "message": "补充"},
    {"missing_slots": ["unknown"], "message": "补充"},
    {"missing_slots": list(STANDARD_SLOTS)[:6], "message": "补充"},
    {"missing_slots": ["N"], "message": ""},
])
def test_clarification_validator_rejects_bad_shapes(arguments):
    with pytest.raises(ValueError):
        validate_clarification_args(arguments)


def test_clarification_validator_rejects_repeated_slot():
    with pytest.raises(ValueError, match="禁止重复追问"):
        validate_clarification_args(
            {"missing_slots": ["N"], "message": "请补充"}, asked_slots=["n"]
        )


@pytest.mark.parametrize("arguments", [
    {"reason": "", "message": "转人工 [1]"},
    {"reason": "reason", "message": ""},
])
def test_escalation_validator_rejects_empty_fields(arguments):
    with pytest.raises(ValueError):
        validate_escalation_args(arguments)


def test_invalid_tool_call_self_corrects_then_closes():
    llm = FakeLLM([
        result("", [call("request_clarification", {"missing_slots": ["bad"], "message": "补充"})]),
        result("", [call("request_clarification", {
            "missing_slots": ["wafer_type"], "message": "已确认比例为 24% [1]，请补充晶圆片型。",
        })]),
    ])
    response, trace = run_v2(request(), FakeStore(), llm, settings())
    assert response.status == "need_clarification"
    assert trace.steps == trace.llm_calls == 2
    assert [c.result["reason"] for c in trace.tool_calls] == ["invalid_clarification", ""]
    assert any("非法槽位名" in message.get("content", "") for message in llm.calls[1][0])


def test_clarification_limit_and_switch_isolation():
    limited = FakeLLM([result("", [call("request_clarification", {
        "missing_slots": ["N"], "message": "请补充 N [1]",
    })]), result("最终回答 [1]")])
    response, trace = run_v2(request(), FakeStore(), limited, settings(max_clarify_turns=0))
    assert limited.calls[0][1] and all(
        tool["function"]["name"] != "request_clarification" for tool in limited.calls[0][1]
    )
    assert trace.tool_calls[0].result["reason"] == "clarify_limit_reached"
    assert response.status == "answered"

    disabled = FakeLLM([result("", [call("escalate_to_human", {"reason": "x", "message": "y"})]), result(REFUSAL)])
    response, trace = run_v2(request(), FakeStore(), disabled, settings(use_clarification=False))
    assert trace.tool_calls[0].result["reason"] == "unknown_tool"
    assert response.status == "rejected"


def test_answer_and_rejection_audit_remain_ordinary_paths():
    answer, answer_trace = run_v2(request(), FakeStore(), FakeLLM([result("普通回答 [1]")]), settings())
    assert answer.status == "answered" and answer.missing_slots == []
    rejected, rejected_trace = run_v2(
        request("无权机密"), FakeStore(), FakeLLM([result(REFUSAL)]),
        settings(use_acl_probe=False),
    )
    assert rejected.status == "rejected"
    assert "post_reject_audit" in rejected_trace.node_trace
    assert answer_trace.route_taken == rejected_trace.route_taken == "v2_3_a_clarification"


def test_cli_and_runner_reject_clarification_for_v0(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", ["cxsim", "ask", "--role", "staff", "--pipeline", "v0", "--clarification", "q"])
    with pytest.raises(SystemExit) as error:
        cli_main()
    assert error.value.code == 2
    with pytest.raises(SystemExit) as error:
        eval_main(["--pipeline", "v0", "--clarification", "--no-judge", "--output-dir", str(tmp_path)])
    assert error.value.code == 2
