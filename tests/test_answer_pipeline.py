
import pytest

from app.models import AnswerStyle
from app.pipelines.graphs import build_answer_graph, build_upload_graph
from app.pipelines.services import KnowledgeService
from app.repositories import ClientRepository
from tests.fakes import FakeChatModel, FakeEmbedder, FakeVectorStore, stage_failure

pytestmark = pytest.mark.integration


@pytest.fixture()
async def client_id(db_session):
    clients = ClientRepository(db_session)
    client = await clients.create(name="Answer Client")
    await db_session.commit()
    return client.id


def make_service(
    db_session, *, draft_replies=None, style_replies=None, style_error=None, store=None
):
    store = store or FakeVectorStore()
    # The fake adapter keeps the question unchanged, so the uploaded vector
    # matches the query vector of the same question.
    adapt_model = FakeChatModel(replies=["как вернуть деньги?"])
    draft_model = FakeChatModel(replies=draft_replies)
    style_model = FakeChatModel(replies=style_replies, error=style_error)
    embedder = FakeEmbedder()
    upload_graph = build_upload_graph(adapt_model, embedder, store)
    answer_graph = build_answer_graph(embedder, store, draft_model, style_model)
    service = KnowledgeService(db_session, store, upload_graph, answer_graph)
    return service, store, draft_model, style_model


async def seed_pair(service, store, client_id, question="как вернуть деньги?"):
    await service.upload_pair(client_id, question, "Верните товар в течение 14 дней")


async def test_answer_without_style(db_session, client_id):
    service, store, draft_model, style_model = make_service(
        db_session, draft_replies=["Верните товар в течение 14 дней."]
    )
    await seed_pair(service, store, client_id)

    result = await service.generate_answer(client_id, "как вернуть деньги?", None)

    assert result.status == "ok"
    assert result.answer == "Верните товар в течение 14 дней."
    assert result.style is None
    assert len(result.sources) == 1
    assert result.sources[0].question == "как вернуть деньги?"
    assert result.sources[0].score >= 0.5

    # Only the draft model was called; style was skipped.
    assert len(draft_model.calls) == 1
    assert style_model.calls == []


async def test_answer_with_style_passes_draft_and_instruction(db_session, client_id):
    style = AnswerStyle(name="дружелюбный", instruction="Отвечай тепло, обращайся на «вы»")
    service, store, draft_model, style_model = make_service(
        db_session,
        draft_replies=["Верните товар в течение 14 дней."],
        style_replies=["Конечно! Просто верните товар в течение 14 дней — и мы всё вернём 🙂"],
    )
    await seed_pair(service, store, client_id)

    result = await service.generate_answer(client_id, "как вернуть деньги?", style)

    assert result.status == "ok"
    assert result.answer.startswith("Конечно!")
    assert result.style is style
    assert result.style.name == "дружелюбный"

    # The second LLM received the draft and the style instruction.
    assert len(style_model.calls) == 1
    system, user = style_model.calls[0]
    assert "Отвечай тепло, обращайся на «вы»" in system
    assert "Верните товар в течение 14 дней." in user


async def test_no_match_without_llm_calls(db_session, client_id):
    service, store, draft_model, style_model = make_service(
        db_session, draft_replies=["не должно вызываться"]
    )
    # Empty knowledge base for this client.

    result = await service.generate_answer(client_id, "совсем другой вопрос", None)

    assert result.status == "no_match"
    assert result.answer is None
    assert result.sources == []
    assert result.style is None
    # LLMs were not called at all.
    assert draft_model.calls == []
    assert style_model.calls == []


async def test_style_llm_failure_returns_stage_error(db_session, client_id):
    style = AnswerStyle(name="строгий", instruction="Быть кратким")
    service, store, draft_model, style_model = make_service(
        db_session,
        draft_replies=["Черновик ответа"],
        style_error=stage_failure("style"),
    )
    await seed_pair(service, store, client_id)

    with pytest.raises(Exception) as exc_info:
        await service.generate_answer(client_id, "как вернуть деньги?", style)

    assert exc_info.value.code == "upstream_unavailable"
    assert exc_info.value.details["stage"] == "style"


async def test_pairs_below_threshold_are_no_match(db_session, client_id):
    # High threshold: even the uploaded pair is filtered out.
    store = FakeVectorStore(score_threshold=0.999)
    service, store, draft_model, _ = make_service(db_session, store=store, draft_replies=["x"])
    await seed_pair(service, store, client_id)

    result = await service.generate_answer(client_id, "другой вопрос", None)
    assert result.status == "no_match"
    assert draft_model.calls == []
