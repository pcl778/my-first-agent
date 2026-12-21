from typing import Literal, Self

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RetrievalConfig(BaseModel):
    top_k: int = Field(default=5, gt=0)
    acl_prefilter: bool = True
    use_bm25: bool = False
    use_rerank: bool = False
    rerank_candidates: int = Field(default=10, gt=0)
    use_version_filter: bool = False
    use_title_enrichment: bool = False
    use_evidence_gate: bool = False
    use_acl_probe: bool = False
    gate_min_cosine: float = Field(default=0.52, ge=0.0, le=1.0)
    gate_min_coverage: float = Field(default=0.40, ge=0.0, le=1.0)
    probe_min_cosine: float = Field(default=0.48, ge=0.0, le=1.0)
    probe_min_coverage: float = Field(default=0.15, ge=0.0, le=1.0)
    probe_min_margin: float = Field(default=0.10, ge=-1.0, le=1.0)

    @model_validator(mode="after")
    def check_candidates(self) -> Self:
        if self.use_rerank and self.rerank_candidates < self.top_k:
            raise ValueError("rerank_candidates 不能小于 top_k")
        if self.use_acl_probe and not self.use_evidence_gate:
            raise ValueError("use_acl_probe 需要同时开启 use_evidence_gate")
        return self


class GenerationConfig(BaseModel):
    use_citation_check: bool = False
    citation_mode: Literal["quote", "lite"] = "quote"
    citation_max_retries: int = Field(default=1, ge=0, le=3)
    mask_acl_denial: bool = True


class AgentConfig(BaseModel):
    use_multi_step: bool = False
    multi_step_mode: Literal["citation_hop", "agent_tool"] = "citation_hop"
    use_clarification: bool = False
    use_calculator: bool = False
    max_calc_calls: int = Field(default=2, ge=1, le=5)
    max_steps: int = Field(default=5, gt=0)
    max_clarify_turns: int = Field(default=2, ge=0)
    token_budget: int = Field(default=12000, gt=0)
    max_context_chunks: int = Field(default=10, gt=0)
    citation_hop_scan_top_n: int = Field(default=3, ge=1, le=10)
    max_search_calls: int = Field(default=2, ge=1, le=5)
    subquery_top_k: int = Field(default=3, ge=1, le=6)
    checkpoint_db_path: str | None = None


class ServiceConfig(BaseModel):
    api_keys_json: str | None = Field(default=None, exclude=True, repr=False)
    candidate_cases_jsonl: str | None = None
    data_dir: str = "data/runtime"
    audit_db_path: str | None = None
    audit_fallback_jsonl: str | None = None
    checkpoint_db_path: str | None = None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
    )

    llm_api_key: SecretStr = Field(exclude=True, repr=False)
    llm_base_url: str
    llm_model_name: str
    siliconflow_api_key: SecretStr = Field(exclude=True, repr=False)
    siliconflow_base_url: str
    siliconflow_model_name: str
    siliconflow_rerank_model: str = "BAAI/bge-reranker-v2-m3"

    judge_api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    judge_base_url: str | None = None
    judge_model_name: str | None = None

    langsmith_tracing: bool = False
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_project: str = "cxsim-agent"
    app_name: str = "cxsim-agent"
    app_environment: str = "development"
    log_level: str = "INFO"

    retrieval: RetrievalConfig = RetrievalConfig()
    generation: GenerationConfig = GenerationConfig()
    agent: AgentConfig = AgentConfig()
    service: ServiceConfig = ServiceConfig()

    @model_validator(mode="after")
    def apply_judge_defaults(self) -> Self:
        self.judge_base_url = self.judge_base_url or self.llm_base_url
        self.judge_model_name = self.judge_model_name or self.llm_model_name
        if self.judge_base_url == self.llm_base_url:
            self.judge_api_key = self.judge_api_key or self.llm_api_key
        self.service.candidate_cases_jsonl = self.service.candidate_cases_jsonl or f"{self.service.data_dir}/candidate_cases.jsonl"
        self.service.audit_db_path = self.service.audit_db_path or f"{self.service.data_dir}/audit.db"
        self.service.audit_fallback_jsonl = self.service.audit_fallback_jsonl or f"{self.service.data_dir}/audit_fallback.jsonl"
        self.service.checkpoint_db_path = self.service.checkpoint_db_path or f"{self.service.data_dir}/checkpoints.db"
        return self

    def safe_snapshot(self) -> dict:
        return self.model_dump(mode="json")


def build_v3_service_settings(base: Settings) -> Settings:
    settings = base.model_copy(deep=True)
    settings.retrieval.acl_prefilter = True
    settings.retrieval.use_bm25 = True
    settings.retrieval.use_version_filter = True
    settings.retrieval.top_k = 6
    settings.retrieval.use_evidence_gate = True
    settings.retrieval.use_acl_probe = True
    settings.agent.use_multi_step = True
    settings.agent.multi_step_mode = "citation_hop"
    settings.agent.max_context_chunks = 10
    settings.agent.use_calculator = True
    settings.agent.use_clarification = True
    settings.agent.checkpoint_db_path = settings.service.checkpoint_db_path
    return settings
