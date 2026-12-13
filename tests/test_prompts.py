import pytest

from app.llm.prompts import (
    PromptMatch,
    adapt_question_messages,
    draft_answer_messages,
    style_messages,
)

MATCHES = [
    PromptMatch(
        qa_id="1",
        question="как вернуть деньги?",
        answer="Верните товар в течение 14 дней",
        score=0.93,
    ),
    PromptMatch(qa_id="2", question="сроки доставки", answer="Доставляем за 3 дня", score=0.81),
]


def test_adapt_question_contains_question():
    system, user = adapt_question_messages("как вернуть деньги??")
    assert system
    assert "как вернуть деньги??" in user


def test_draft_prompt_contains_question_and_all_pairs():
    system, user = draft_answer_messages("когда придёт заказ?", MATCHES)
    assert "когда придёт заказ?" in user
    for match in MATCHES:
        assert match.question in user
        assert match.answer in user
    assert system  # system prompt exists


def test_draft_prompt_rejects_empty_matches():
    with pytest.raises(ValueError):
        draft_answer_messages("вопрос", [])


def test_style_prompt_contains_draft_and_instruction():
    instruction = "Отвечай дружелюбно и с эмодзи"
    system, user = style_messages("Черновик ответа", instruction)
    assert instruction in system
    assert "Черновик ответа" in user
