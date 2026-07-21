"""
EchoProvider — NOT a real feature.

Its only job: if you run the app with CHAT_PROVIDER=echo and something
breaks outside of this file, that means OpenAI-specific assumptions have
leaked into orchestration/tool-calling code. Use it to sanity-check the
LLMProvider abstraction, then ignore it until real multi-provider work
(e.g. Ollama) begins.
"""

from app.providers.base import LLMProvider, LLMResponse


class EchoProvider(LLMProvider):
    def chat(self, messages, tools=None, system_prompt=None) -> LLMResponse:
        last_user_msg = messages[-1]["content"] if messages else ""
        return LLMResponse(
            content=f"[echo] you said: {last_user_msg}",
            tool_calls=None,
            finish_reason="stop",
            usage={"input_tokens": 0, "output_tokens": 0},
        )
