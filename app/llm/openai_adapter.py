from typing import Any

from openai import AsyncOpenAI

from app.core.config import EmbeddingSettings, LLMSettings
from app.core.errors import AppError, upstream_failure
from app.llm.base import ChatModel, Embedder


class OpenAIChatModel(ChatModel):
    """Adapter for an OpenAI-compatible chat API (one instance per config block)."""

    def __init__(
        self,
        config: LLMSettings,
        stage: str,
        client: AsyncOpenAI | None = None,
    ):
        self._stage = stage
        self._model = config.model
        self._temperature = config.temperature
        self._max_tokens = config.max_tokens
        self._client = client or AsyncOpenAI(
            base_url=config.base_url,
            api_key=config.api_key or "unset",
            timeout=config.timeout,
        )

    async def complete(self, system: str, user: str) -> str:
        try:
            response: Any = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
            return response.choices[0].message.content or ""
        except AppError:
            raise
        except Exception as exc:  # timeout, connection, provider error
            raise upstream_failure(self._stage, type(exc).__name__) from exc


class OpenAIEmbedder(Embedder):
    """Adapter for an OpenAI-compatible embeddings API."""

    STAGE = "embed"

    def __init__(
        self,
        config: EmbeddingSettings,
        client: AsyncOpenAI | None = None,
    ):
        self._model = config.model
        self._client = client or AsyncOpenAI(
            base_url=config.base_url,
            api_key=config.api_key or "unset",
            timeout=config.timeout,
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response: Any = await self._client.embeddings.create(
                model=self._model,
                input=texts,
            )
            return [item.embedding for item in response.data]
        except Exception as exc:  # timeout, connection, provider error
            raise upstream_failure(self.STAGE, type(exc).__name__) from exc
