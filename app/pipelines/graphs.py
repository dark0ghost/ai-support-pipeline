"""LangGraph graphs for the two pipelines (design decision 2).

Graphs are assembled once at startup: adapters are passed as arguments,
per-request objects (DB session, client, style) travel in `configurable`.
"""

from typing import TypedDict

from langgraph.graph import END, StateGraph

from app.core.errors import upstream_failure
from app.llm.base import ChatModel, Embedder
from app.llm.prompts import (
    PromptMatch,
    adapt_question_messages,
    draft_answer_messages,
    style_messages,
)
from app.repositories import QaPairRepository
from app.vector.store import QdrantVectorStore, ScoredPair

STORE_STAGE = "store"


class UploadState(TypedDict, total=False):
    question: str
    answer: str
    adapted_question: str
    vector: list[float]
    qa_id: str


class AnswerState(TypedDict, total=False):
    question: str
    vector: list[float]
    matches: list[ScoredPair]
    draft: str
    final_answer: str
    style_instruction: str


def build_upload_graph(chat_model: ChatModel, embedder: Embedder, store: QdrantVectorStore):
    """adapt -> embed -> store."""

    async def adapt(state: UploadState, config) -> dict:
        system, user = adapt_question_messages(state["question"])
        adapted = await chat_model.complete(system, user)
        return {"adapted_question": adapted}

    async def embed(state: UploadState, config) -> dict:
        vector = (await embedder.embed([state["adapted_question"]]))[0]
        return {"vector": vector}

    async def store_pair(state: UploadState, config) -> dict:
        session = config["configurable"]["session"]
        client_id = config["configurable"]["client_id"]
        created_by = config["configurable"].get("created_by")

        # Decision 4 order: row first, then the point, commit last.
        pair = await QaPairRepository(session).create(
            client_id=client_id,
            question=state["question"],
            adapted_question=state["adapted_question"],
            answer=state["answer"],
            created_by=created_by,
        )
        # A failure here leaves the transaction uncommitted: the row disappears.
        await store.upsert_pair(
            client_id=client_id,
            qa_id=pair.id,
            question=state["question"],
            answer=state["answer"],
            vector=state["vector"],
        )
        try:
            await session.commit()
        except Exception as exc:
            # Compensating action: remove the orphan point.
            await store.delete_pair(pair.id)
            await session.rollback()
            raise upstream_failure(STORE_STAGE, type(exc).__name__) from exc

        return {"qa_id": str(pair.id)}

    graph = StateGraph(UploadState)
    graph.add_node("adapt", adapt)
    graph.add_node("embed", embed)
    graph.add_node("store", store_pair)
    graph.set_entry_point("adapt")
    graph.add_edge("adapt", "embed")
    graph.add_edge("embed", "store")
    graph.add_edge("store", END)
    return graph.compile()


def build_answer_graph(
    embedder: Embedder,
    store: QdrantVectorStore,
    draft_model: ChatModel,
    style_model: ChatModel,
):
    """embed -> retrieve -> (draft) -> (style), with conditional branches."""

    async def embed(state: AnswerState, config) -> dict:
        vector = (await embedder.embed([state["question"]]))[0]
        return {"vector": vector}

    async def retrieve(state: AnswerState, config) -> dict:
        client_id = config["configurable"]["client_id"]
        matches = await store.search(client_id=client_id, vector=state["vector"])
        return {"matches": matches}

    def has_matches(state: AnswerState) -> str:
        return "draft" if state["matches"] else "no_match"

    async def draft(state: AnswerState, config) -> dict:
        matches = [
            PromptMatch(qa_id=str(m.qa_id), question=m.question, answer=m.answer, score=m.score)
            for m in state["matches"]
        ]
        system, user = draft_answer_messages(state["question"], matches)
        text = await draft_model.complete(system, user)
        return {"draft": text, "final_answer": text}

    def has_style(state: AnswerState) -> str:
        return "style" if state.get("style_instruction") else "done"

    async def restyle(state: AnswerState, config) -> dict:
        system, user = style_messages(state["draft"], state["style_instruction"])
        text = await style_model.complete(system, user)
        return {"final_answer": text}

    graph = StateGraph(AnswerState)
    graph.add_node("embed", embed)
    graph.add_node("retrieve", retrieve)
    graph.add_node("draft", draft)
    graph.add_node("style", restyle)
    graph.set_entry_point("embed")
    graph.add_edge("embed", "retrieve")
    graph.add_conditional_edges("retrieve", has_matches, {"draft": "draft", "no_match": END})
    graph.add_conditional_edges("draft", has_style, {"style": "style", "done": END})
    graph.add_edge("style", END)
    return graph.compile()
