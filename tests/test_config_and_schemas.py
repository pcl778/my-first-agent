import json

import pytest
from pydantic import ValidationError

from cxsim_agent.config import Settings
from cxsim_agent.schemas import InternalTrace, PublicResponse


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    path = tmp_path / ".env"
    path.write_text(
        "LLM_API_KEY=fixture-main\nLLM_BASE_URL=https://main.invalid\nLLM_MODEL_NAME=main\n"
        "SILICONFLOW_API_KEY=fixture-vector\nSILICONFLOW_BASE_URL=https://vector.invalid\n"
        "SILICONFLOW_MODEL_NAME=embedding\n",
        encoding="utf-8",
    )
    return path


def test_dotenv_and_defaults(env_file):
    settings = Settings()
    assert all(
        (
            settings.llm_api_key,
            settings.llm_base_url,
            settings.llm_model_name,
            settings.siliconflow_api_key,
            settings.siliconflow_base_url,
            settings.siliconflow_model_name,
        )
    )
    assert settings.judge_api_key == settings.llm_api_key
    assert settings.judge_model_name == settings.llm_model_name
    assert settings.judge_base_url == settings.llm_base_url
    assert settings.retrieval.acl_prefilter
    assert settings.generation.mask_acl_denial
    assert settings.agent.max_steps == 5
    assert settings.agent.max_clarify_turns == 2
    assert settings.agent.token_budget == 12000


def test_safe_snapshot(env_file, monkeypatch):
    monkeypatch.setenv("JUDGE_API_KEY", "fixture-judge")
    monkeypatch.setenv("RETRIEVAL__USE_BM25", "false")
    snapshot = Settings().safe_snapshot()
    assert snapshot["retrieval"]["use_bm25"] is False
    serialized = json.dumps(snapshot)
    assert "api_key" not in serialized.lower()
    assert "fixture-" not in serialized


def test_independent_judge_does_not_receive_main_key(env_file, monkeypatch):
    monkeypatch.setenv("JUDGE_BASE_URL", "https://judge.invalid")
    assert Settings().judge_api_key is None


def test_public_trace_isolation():
    trace = InternalTrace(
        request_id="r",
        user_id="u",
        tenant_id="cx",
        config_snapshot={},
        internal_reason="acl_denied",
    )
    response = PublicResponse(
        request_id=trace.request_id, status="rejected", answer_text="资料不足"
    )
    payload = response.model_dump()
    assert set(payload) == {
        "request_id",
        "status",
        "answer_text",
        "citations",
        "missing_slots",
    }
    assert payload.keys() & trace.model_dump().keys() == {"request_id"}
    for field, value in {
        "trace": trace,
        "internal_reason": trace.internal_reason,
    }.items():
        with pytest.raises(ValidationError):
            PublicResponse.model_validate({**payload, field: value})
