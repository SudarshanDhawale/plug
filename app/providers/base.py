"""
Provider abstraction — see project plan section 5.3 / 5.3.1.

LLMProvider and EmbeddingProvider are DELIBERATELY separate interfaces.
Do not merge them, even though today's only implementation (OpenAI) happens
to offer both — see plan doc for the reasoning.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] | None
    finish_reason: str
    usage: dict = field(default_factory=dict)  # {"input_tokens": int, "output_tokens": int}


class LLMProvider(ABC):
    """Chat/reasoning interface. Implementations must normalize their
    native API response into LLMResponse — normalization is the actual
    engineering work here, treat it as its own tested unit."""

    @abstractmethod
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        ...


class EmbeddingProvider(ABC):
    """Text -> vector interface. Kept separate from LLMProvider on purpose."""

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        ...
