from decimal import Decimal, getcontext

import pytest

from cxsim_agent.cli import main as cli_main
from cxsim_agent.clients import ChatResult, ToolCall
from cxsim_agent.config import Settings
from cxsim_agent.pipelines.v2_graph import run_v2
from cxsim_agent.schemas import DocumentChunk, DocumentMeta, QueryRequest, UserIdentity
from cxsim_agent.tools.calculator import (
    CalculatorError,
    evaluate_batch,
    evaluate_decimal_expression,
    round_decimal_half_up,
)
from eval.runner import main as eval_main


@pytest.mark.parametrize(
    ("expression", "expected", "inexact"),
    [("0.1 + 0.2", "0.3", False), ("1 / 3", "0.3333333333333333333333333333", True)],
)
def test_decimal_expression_precision(expression, expected, inexact):
    value, actual_inexact = evaluate_decimal_expression(expression)
    assert str(value) == expected
    assert actual_inexact is inexact


@pytest.mark.parametrize(
    ("value", "digits", "expected"),
    [("2.5", 0, "3"), ("-2.5", 0, "-3"), ("1.25", 1, "1.3"),
     ("0.005", 2, "0.01"), ("-0.004", 2, "0.00")],
)
def test_round_half_up_boundaries(value, digits, expected):
    assert round_decimal_half_up(Decimal(value), digits) == expected


def test_business_formulas_and_local_context():
    before = getcontext().copy()
    assert evaluate_batch([{
        "label": "套刻",
        "expression": "max(0, abs(-6.2) - 5.0) / 5.0 * 100",
    }])[0]["value"] == "24"
    assert evaluate_batch([{
        "label": "套刻",
        "expression": "max(0, abs(7.51) - 5.0) / 5.0 * 100",
    }])[0]["value"] == "50.2"
    assert evaluate_batch([{
        "label": "RMA中档封顶", "expression": "min(300 * 5000 * 0.15, 200000)", "round_digits": 2,
    }])[0]["rounded"] == "200000.00"
    assert evaluate_batch([{
        "label": "RMA高档", "expression": "301 * 5000 * 0.30", "round_digits": 2,
    }])[0]["rounded"] == "451500.00"
    after = getcontext()
    assert (after.prec, after.rounding, after.Emax, after.Emin) == (
        before.prec, before.rounding, before.Emax, before.Emin
    )


@pytest.mark.parametrize("expression", [
    "__import__('os').system('ls')", "eval('1+1')", "().__class__", "[1,2][0]",
    "x + 1", "[i for i in range(3)]", "lambda x: x", "2 ** 10", "9 ** 9 ** 9",
    "1e20", "1e309", "1e10 * 1e10", "True + 1", "abs(1, 2)", "min(1)",
    "abs(x=1)", "1 / 0",
    "+".join(["1"] * 65), "abs(" * 17 + "1" + ")" * 17,
    "1" * 257,
])
def test_ast_whitelist_rejects_escape_and_dos_inputs(expression):
    with pytest.raises(CalculatorError):
        evaluate_decimal_expression(expression)


@pytest.mark.parametrize("digits", [-1, 7, True, 1.5])
def test_invalid_round_digits_rejected(digits):
    with pytest.raises(CalculatorError):
        evaluate_batch([{"label": "x", "expression": "1", "round_digits": digits}])


def test_batch_shape_and_types_are_strict():
    for items in ([], [{"label": "x", "expression": "1"}] * 11):
        with pytest.raises(CalculatorError):
            evaluate_batch(items)
    for item in ({"label": "", "expression": "1"}, {"label": "x", "expression": ""}):
        with pytest.raises(CalculatorError):
            evaluate_batch([item])
    assert evaluate_batch([{"label": "x", "expression": "1", "round_digits": None}])[0]["value"] == "1"


class FakeLLM:
    def __init__(self):
        self.calls = []
        self.results = [
            ChatResult("计算中", (ToolCall("c1", "calculate", {"items": [
                {"label": "a", "expression": "0.1 + 0.2"},
                {"label": "b", "expression": "1 / 3", "round_digits": 2},
            ]}, '{"items":[]}'),), "tool_calls", 3, 2, 5, 1),
            ChatResult("结果为 0.3 和 0.33 [1]", (), "stop", 4, 3, 7, 2),
        ]

    def chat(self, messages, tools=None, tool_choice=None):
        self.calls.append((messages, tools, tool_choice))
        return self.results.pop(0)


class FakeStore:
    def __init__(self):
        meta = DocumentMeta(
            doc_id="DOC-TEST-01", title="测试条款", version="v1", doc_status="active",
            policy_id="p", effective_date="2025-01-01", acl_tenant="cxsim",
            visibility="tenant_public",
        )
        self.chunk = DocumentChunk(
            chunk_id="DOC-TEST-01#1", meta=meta, section="1", location="1", text="计算规则。"
        )

    def search_with_signals(self, *args, **kwargs):
        return ([(self.chunk, 1.0)], [], type("Signals", (), {
            "auth_max_cosine": 1.0, "auth_max_coverage": 1.0,
        })(), [[1.0]])

    def fetch_chunks_by_doc_ids(self, *args, **kwargs):
        return [], []


class SequenceLLM:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def chat(self, messages, tools=None, tool_choice=None):
        self.calls.append((messages, tools, tool_choice))
        return self.results.pop(0)


def calculator_settings(**agent):
    return Settings(
        _env_file=None, llm_api_key="stub", llm_base_url="https://invalid",
        llm_model_name="stub", siliconflow_api_key="stub", siliconflow_base_url="https://invalid",
        siliconflow_model_name="stub", retrieval={"top_k": 1}, agent={
            "use_calculator": True, "max_steps": 5, "max_context_chunks": 10, **agent,
        },
    )


def calculator_request():
    return QueryRequest(
        question="计算", user=UserIdentity(user_id="u", tenant_id="cxsim", groups=()), thread_id="t"
    )


def calc_call(call_id, expression):
    items = [{"label": "x", "expression": expression}]
    return ToolCall(call_id, "calculate", {"items": items}, '{"items": []}')


def test_calculator_guardrails_and_tool_boundaries():
    valid = calc_call("1", "1 + 1")
    repeated = calc_call("2", "1+1")
    llm = SequenceLLM([
        ChatResult("", (valid,), "tool_calls", 1, 1, 2),
        ChatResult("", (repeated,), "tool_calls", 1, 1, 2),
        ChatResult("最终", (), "stop", 1, 1, 2),
    ])
    _, trace = run_v2(calculator_request(), FakeStore(), llm, calculator_settings())
    assert [call.result["reason"] for call in trace.tool_calls if call.tool_name == "calculate"] == ["", "duplicate_calc"]

    limited = SequenceLLM([
        ChatResult("", (valid,), "tool_calls", 1, 1, 2),
        ChatResult("", (calc_call("2", "2 + 2"),), "tool_calls", 1, 1, 2),
        ChatResult("最终", (), "stop", 1, 1, 2),
    ])
    _, limited_trace = run_v2(
        calculator_request(), FakeStore(), limited, calculator_settings(max_calc_calls=1)
    )
    assert limited.calls[1][1] is None
    assert limited_trace.tool_calls[-1].result["reason"] == "calc_limit_reached"

    invalid = SequenceLLM([
        ChatResult("", (calc_call("1", "2 ** 10"),), "tool_calls", 1, 1, 2),
        ChatResult("修正后", (), "stop", 1, 1, 2),
    ])
    _, invalid_trace = run_v2(calculator_request(), FakeStore(), invalid, calculator_settings())
    assert invalid_trace.tool_calls[-1].result["reason"] == "invalid_expression"
    assert invalid_trace.node_trace.count("tool_exec") == 1

    search = SequenceLLM([
        ChatResult("", (ToolCall("s", "search_knowledge", {"query": "q"}, "{}"),), "tool_calls", 1, 1, 2),
        ChatResult("最终", (), "stop", 1, 1, 2),
    ])
    _, search_trace = run_v2(calculator_request(), FakeStore(), search, calculator_settings())
    assert search_trace.tool_calls[-1].result["reason"] == "unknown_tool"

    budget = SequenceLLM([ChatResult("", (valid,), "tool_calls", 10, 1, 11)])
    _, budget_trace = run_v2(
        calculator_request(), FakeStore(), budget, calculator_settings(token_budget=5)
    )
    assert budget_trace.internal_reason == "budget_exceeded"

    direct = SequenceLLM([ChatResult("概念回答", (), "stop", 1, 1, 2)])
    _, direct_trace = run_v2(calculator_request(), FakeStore(), direct, calculator_settings())
    assert direct_trace.tool_calls == [] and direct_trace.steps == 1


def test_calculator_cli_and_runner_validation(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", ["cxsim", "ask", "--role", "staff", "--pipeline", "v0", "--calculator", "q"])
    with pytest.raises(SystemExit) as error:
        cli_main()
    assert error.value.code == 2
    for value in ("0", "6"):
        with pytest.raises(SystemExit) as error:
            eval_main(["--pipeline", "v2", "--calculator", "--max-calc-calls", value,
                       "--no-judge", "--output-dir", str(tmp_path)])
        assert error.value.code == 2


def test_calculator_integrates_with_citation_hop_and_audits_results():
    settings = Settings(
        _env_file=None, llm_api_key="stub", llm_base_url="https://invalid",
        llm_model_name="stub", siliconflow_api_key="stub", siliconflow_base_url="https://invalid",
        siliconflow_model_name="stub", retrieval={"top_k": 1}, agent={
            "use_multi_step": True, "multi_step_mode": "citation_hop", "use_calculator": True,
            "max_calc_calls": 2, "max_steps": 4, "max_context_chunks": 10,
        },
    )
    request = QueryRequest(
        question="计算两个数", user=UserIdentity(user_id="u", tenant_id="cxsim", groups=()), thread_id="t"
    )
    llm = FakeLLM()
    response, trace = run_v2(request, FakeStore(), llm, settings)
    assert response.status == "answered"
    assert trace.node_trace == ["retrieve", "evidence_gate", "expand_references", "agent_step", "tool_exec", "agent_step", "finalize"]
    assert trace.route_taken == "v2_2_calculator"
    assert trace.steps == trace.llm_calls == 2
    assert trace.token_usage["total_tokens"] == 12
    calc = next(call for call in trace.tool_calls if call.tool_name == "calculate")
    assert calc.result["results"][0]["value"] == "0.3"
    assert trace.evidence_signals["calc_calls"] == 1
    assert trace.config_snapshot["agent"]["use_calculator"] is True
    assert trace.config_snapshot["agent"]["max_calc_calls"] == 2
    assert llm.calls[0][1][0]["function"]["name"] == "calculate"
    assert '"0.33"' in llm.calls[1][0][-1]["content"]
