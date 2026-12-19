from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched
from typing import Protocol

import httpx

from .config import Settings


class EmbeddingClient(Protocol):
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class LLMClient(Protocol):
    def generate(self, prompt: str) -> LLMResult: ...


class SiliconFlowEmbeddingClient:
    def __init__(self, settings: Settings, batch_size: int = 16):
        self.settings = settings
        self.batch_size = batch_size

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        s = self.settings
        vectors = []
        with httpx.Client(
            base_url=s.siliconflow_base_url,
            timeout=45,
            headers={
                "Authorization": f"Bearer {s.siliconflow_api_key.get_secret_value()}"
            },
        ) as client:
            for batch in batched(texts, self.batch_size):
                response = client.post(
                    "embeddings",
                    json={"model": s.siliconflow_model_name, "input": batch},
                )
                response.raise_for_status()
                rows = sorted(response.json()["data"], key=lambda row: row["index"])
                if [row["index"] for row in rows] != list(range(len(batch))):
                    raise ValueError("Embedding 返回的向量序号不完整")
                vectors.extend(row["embedding"] for row in rows)
        return vectors


class OpenAICompatLLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    def generate(self, prompt: str) -> LLMResult:
        s = self.settings
        response = httpx.post(
            s.llm_base_url.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {s.llm_api_key.get_secret_value()}"},
            json={
                "model": s.llm_model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            },
            timeout=90,
        )
        response.raise_for_status()
        data = response.json()
        usage = data["usage"]
        return LLMResult(
            data["choices"][0]["message"]["content"].strip(),
            usage["prompt_tokens"],
            usage["completion_tokens"],
            usage["total_tokens"],
        )
