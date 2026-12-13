from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    """Requests reject unknown fields so client data cannot be spoofed."""

    model_config = ConfigDict(extra="forbid")


class ClientBrief(StrictModel):
    id: UUID
    name: str


class UserInfo(StrictModel):
    id: UUID
    email: str
    role: str
    client: ClientBrief | None = None


class LoginRequest(StrictModel):
    email: str = Field(min_length=1)
    password: str = Field(min_length=1)


class RefreshRequest(StrictModel):
    refresh_token: str = Field(min_length=1)


class LogoutRequest(RefreshRequest):
    pass


class ChangePasswordRequest(StrictModel):
    current_password: str = Field(min_length=1)
    new_password: str = Field(min_length=8)


class TokenResponse(StrictModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserInfo


# --- Knowledge base: pairs and answers ---------------------------------------


class QaPairUploadRequest(StrictModel):
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=8000)


class QaPairCreatedResponse(StrictModel):
    id: UUID
    question: str
    answer: str
    adapted_question: str


class QaPairItem(StrictModel):
    id: UUID
    question: str
    answer: str
    adapted_question: str
    created_at: datetime


class QaPairListResponse(StrictModel):
    items: list[QaPairItem]
    total: int


class AnswerRequest(StrictModel):
    question: str = Field(min_length=1, max_length=4000)


class AnswerSource(StrictModel):
    qa_id: UUID
    question: str
    score: float


class AppliedStyle(StrictModel):
    id: UUID
    name: str


class AnswerResponse(StrictModel):
    status: str  # "ok" | "no_match"
    answer: str | None
    sources: list[AnswerSource]
    style: AppliedStyle | None
