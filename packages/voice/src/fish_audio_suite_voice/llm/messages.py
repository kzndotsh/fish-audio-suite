"""The chat message shape the voice app sends to its language model."""

from __future__ import annotations

from typing import Literal, TypedDict

__all__ = [
    "ChatMessage",
    "ChatRole",
]

ChatRole = Literal["system", "user", "assistant"]


class ChatMessage(TypedDict):
    """One chat message in the shape OpenAI-style APIs take."""

    role: ChatRole
    content: str
