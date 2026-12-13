from abc import ABC, abstractmethod


class ChatModel(ABC):
    """Port: a text-to-text model (design decision 6)."""

    @abstractmethod
    async def complete(self, system: str, user: str) -> str:
        """Return the model answer as plain text."""


class Embedder(ABC):
    """Port: turns texts into fixed-size vectors."""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per input text."""
