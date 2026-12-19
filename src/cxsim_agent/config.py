from typing import Self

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

    @model_validator(mode="after")
    def check_candidates(self) -> Self:
        if self.use_rerank and self.rerank_candidates < self.top_k:
            raise ValueError("rerank_candidates 不能小于 top_k")
        return self


class GenerationConfig(BaseModel):
    use_citation_check: bool = True
    mask_acl_denial: bool = True


class AgentConfig(BaseModel):
    use_multi_step: bool = True
    use_clarification: bool = True
    use_calculator: bool = True
    max_steps: int = Field(default=5, gt=0)
    max_clarify_turns: int = Field(default=2, ge=0)
    token_budget: int = Field(default=12000, gt=0)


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

    @model_validator(mode="after")
    def apply_judge_defaults(self) -> Self:
        self.judge_base_url = self.judge_base_url or self.llm_base_url
        self.judge_model_name = self.judge_model_name or self.llm_model_name
        if self.judge_base_url == self.llm_base_url:
            self.judge_api_key = self.judge_api_key or self.llm_api_key
        return self

    def safe_snapshot(self) -> dict:
        return self.model_dump(mode="json")
