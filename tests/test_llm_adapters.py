from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import openai
import pytest

from app.core.config import EmbeddingSettings, LLMSettings
from app.core.errors import AppError
from app.llm.openai_adapter import OpenAIChatModel, OpenAIEmbedder

LLM_CONFIG = LLMSettings(
    base_url="http://llm.test/v1",
    api_key="test-key",
    model="test-model",
    timeout=5.0,
    temperature=0.1,
    max_tokens=100,
)
EMBEDDING_CONFIG = EmbeddingSettings(
    base_url="http://embed.test/v1",
    api_key="test-key",
    model="test-embed",
    timeout=5.0,
    dimension=8,
)


def fake_chat_client(content: str) -> SimpleNamespace:
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message)
    response = SimpleNamespace(choices=[choice])
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=response)))
    )


def failing_chat_client(exc: Exception) -> SimpleNamespace:
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=exc)))
    )


def fake_embed_client(vectors: list[list[float]]) -> SimpleNamespace:
    data = [SimpleNamespace(embedding=v) for v in vectors]
    response = SimpleNamespace(data=data)
    return SimpleNamespace(embeddings=SimpleNamespace(create=AsyncMock(return_value=response)))


def failing_embed_client(exc: Exception) -> SimpleNamespace:
    return SimpleNamespace(embeddings=SimpleNamespace(create=AsyncMock(side_effect=exc)))


async def test_chat_model_returns_text():
    model = OpenAIChatModel(LLM_CONFIG, stage="draft", client=fake_chat_client("Готовый ответ"))
    assert await model.complete("system", "user") == "Готовый ответ"


async def test_chat_model_sends_system_and_user():
    client = fake_chat_client("ok")
    model = OpenAIChatModel(LLM_CONFIG, stage="draft", client=client)
    await model.complete("sys-prompt", "usr-prompt")
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "test-model"
    assert kwargs["messages"][0] == {"role": "system", "content": "sys-prompt"}
    assert kwargs["messages"][1] == {"role": "user", "content": "usr-prompt"}


async def test_chat_timeout_becomes_stage_failure():
    request = httpx.Request("POST", "http://llm.test/v1")
    timeout = openai.APITimeoutError(request)
    model = OpenAIChatModel(LLM_CONFIG, stage="draft", client=failing_chat_client(timeout))
    with pytest.raises(AppError) as exc_info:
        await model.complete("s", "u")
    assert exc_info.value.status_code == 502
    assert exc_info.value.code == "upstream_unavailable"
    assert exc_info.value.details["stage"] == "draft"


async def test_chat_provider_error_becomes_stage_failure():
    provider_error = openai.APIConnectionError(request=httpx.Request("POST", "http://llm.test/v1"))
    model = OpenAIChatModel(LLM_CONFIG, stage="style", client=failing_chat_client(provider_error))
    with pytest.raises(AppError) as exc_info:
        await model.complete("s", "u")
    assert exc_info.value.details["stage"] == "style"


async def test_embedder_returns_vectors():
    vectors = [[0.1] * 8, [0.2] * 8]
    embedder = OpenAIEmbedder(EMBEDDING_CONFIG, client=fake_embed_client(vectors))
    result = await embedder.embed(["первый", "второй"])
    assert result == vectors
    assert len(result[0]) == 8


async def test_embedder_error_becomes_stage_failure():
    embedder = OpenAIEmbedder(EMBEDDING_CONFIG, client=failing_embed_client(RuntimeError("down")))
    with pytest.raises(AppError) as exc_info:
        await embedder.embed(["текст"])
    assert exc_info.value.status_code == 502
    assert exc_info.value.code == "upstream_unavailable"
    assert exc_info.value.details["stage"] == "embed"


async def test_embedder_empty_input_no_call():
    client = fake_embed_client([])
    embedder = OpenAIEmbedder(EMBEDDING_CONFIG, client=client)
    assert await embedder.embed([]) == []
    client.embeddings.create.assert_not_called()
