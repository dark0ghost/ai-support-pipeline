"""Prompts for the two pipelines (design decision 6: plain text answers)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PromptMatch:
    """A knowledge pair handed to the draft prompt."""

    qa_id: str
    question: str
    answer: str
    score: float


ADAPT_QUESTION_SYSTEM = (
    "Ты помощник, который готовит вопросы для поиска по базе знаний. "
    "Перепиши вопрос пользователя как самостоятельный вопрос без обращений и лишних слов, "
    "сохранив язык и смысл. Верни только переписанный вопрос."
)


def adapt_question_messages(question: str) -> tuple[str, str]:
    """Messages for rewriting a user question before embedding."""
    return ADAPT_QUESTION_SYSTEM, question


DRAFT_ANSWER_SYSTEM = (
    "Ты помощник поддержки. Отвечай только на основе приведённых пар «вопрос — ответ». "
    "Если пар недостаточно для ответа, напиши ровно: недостаточно данных. "
    "Не придумывай факты, которых нет в парах."
)


def draft_answer_messages(question: str, matches: list[PromptMatch]) -> tuple[str, str]:
    """Messages for drafting an answer from the retrieved pairs."""
    if not matches:
        raise ValueError("draft_answer_messages requires at least one match")
    pairs = "\n\n".join(
        f"Пара {i + 1}:\nВопрос: {m.question}\nОтвет: {m.answer}" for i, m in enumerate(matches)
    )
    user = (
        f"Пары из базы знаний:\n{pairs}\n\n"
        f"Вопрос пользователя: {question}\n\n"
        "Составь ответ на вопрос пользователя на основе этих пар."
    )
    return DRAFT_ANSWER_SYSTEM, user


STYLE_SYSTEM_TEMPLATE = (
    "Ты редактор ответов поддержки. Приведи ответ к нужному стилю, не меняя факты. "
    "Инструкция стиля: {instruction}"
)


def style_messages(draft: str, style_instruction: str) -> tuple[str, str]:
    """Messages for restyling a draft answer."""
    system = STYLE_SYSTEM_TEMPLATE.format(instruction=style_instruction)
    user = (
        f"Ответ:\n{draft}\n\n"
        "Приведи этот ответ к стилю из инструкции. Верни только итоговый текст ответа."
    )
    return system, user
