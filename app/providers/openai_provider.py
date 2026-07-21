"""
OpenAI implementation of LLMProvider + EmbeddingProvider.

TODO (Milestone 0):
  - chat(): call OpenAI's chat completions/responses API, normalize
    tool_calls into ToolCall objects, normalize usage into
    {"input_tokens", "output_tokens"}.
  - Keep all OpenAI-specific response parsing IN THIS FILE. If orchestration
    code (app/agent/) ever needs to check `if isinstance(x, OpenAIWhatever)`,
    the abstraction has failed — go back to base.py and fix the contract
    instead of patching around it here.

Run against EchoProvider first (see echo_provider.py) to confirm the
orchestration layer doesn't assume anything OpenAI-specific before wiring
this up for real.
"""

from app.providers.base import EmbeddingProvider, LLMProvider, LLMResponse


class OpenAIProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.api_key = api_key
        self.model = model
        # TODO: init OpenAI client

    def chat(self, messages, tools=None, system_prompt=None) -> LLMResponse:
        raise NotImplementedError("Milestone 0")


class OpenAIEmbedding(EmbeddingProvider):
    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        self.api_key = api_key
        self.model = model
        # TODO: init OpenAI client

    def embed(self, text: str) -> list[float]:
        raise NotImplementedError("Milestone 0")
