"""Process-wide pipelines built once from configuration (design decision 2)."""

from dataclasses import dataclass

from app.core.config import settings
from app.llm.openai_adapter import OpenAIChatModel, OpenAIEmbedder
from app.pipelines.graphs import build_answer_graph, build_upload_graph
from app.vector import get_vector_store


@dataclass(frozen=True)
class Pipelines:
    upload_graph: object
    answer_graph: object
    store: object


_pipelines: Pipelines | None = None


def get_pipelines() -> Pipelines:
    global _pipelines
    if _pipelines is None:
        store = get_vector_store()
        # The same answer-model config backs two stages with different names:
        # question adaptation (upload) and draft (answer).
        adapt_model = OpenAIChatModel(settings.llm_answer, stage="adapt")
        draft_model = OpenAIChatModel(settings.llm_answer, stage="draft")
        style_model = OpenAIChatModel(settings.llm_style, stage="style")
        embedder = OpenAIEmbedder(settings.embedding)
        _pipelines = Pipelines(
            upload_graph=build_upload_graph(adapt_model, embedder, store),
            answer_graph=build_answer_graph(embedder, store, draft_model, style_model),
            store=store,
        )
    return _pipelines


def set_pipelines(pipelines: Pipelines | None) -> None:
    global _pipelines
    _pipelines = pipelines


__all__ = ["Pipelines", "get_pipelines", "set_pipelines"]
