"""Custom LiteLLM provider with Gemini compatibility fixes.

Lifted from ein-agent (ein_agent_worker/models/gemini_litellm_provider.py).

Gemini requires that a conversation end with a user message. The OpenAI Agents
SDK can produce inputs that end on an assistant message, which Gemini rejects
with "Please ensure that single turn requests end with a user role...". This
provider appends a synthetic user message when that happens. It is a safe
drop-in for non-Gemini models too.
"""

from typing import Any

from agents import Model
from agents.extensions.models.litellm_model import LitellmModel
from agents.extensions.models.litellm_provider import LitellmProvider
from agents.models.interface import ModelProvider


class GeminiCompatibleLitellmModel(LitellmModel):
    """LiteLLM model that guarantees the conversation ends on a user message."""

    async def _fetch_response(
        self,
        system_instructions: str | None,
        input: str | list[Any],  # noqa: A002
        model_settings: Any,
        tools: list[Any],
        output_schema: Any | None,
        handoffs: list[Any],
        span: Any,
        tracing: Any,
        stream: bool = False,
        prompt: Any | None = None,
    ) -> Any:
        is_gemini = self.model.startswith('gemini/') or self.model.startswith('gemini-')

        if is_gemini and isinstance(input, list) and input:
            last_message = input[-1]
            if hasattr(last_message, 'get') and last_message.get('role') == 'assistant':
                input = [  # noqa: A001
                    *input,
                    {
                        'role': 'user',
                        'content': 'Please continue with the task based on the context above.',
                    },
                ]

        return await super()._fetch_response(
            system_instructions=system_instructions,
            input=input,
            model_settings=model_settings,
            tools=tools,
            output_schema=output_schema,
            handoffs=handoffs,
            span=span,
            tracing=tracing,
            stream=stream,
            prompt=prompt,
        )


class GeminiCompatibleLitellmProvider(ModelProvider):
    """Drop-in LiteLLM provider that handles Gemini's message-ordering rule."""

    def __init__(self) -> None:
        self._base_provider = LitellmProvider()

    def get_model(self, model_name: str | None) -> Model:
        if model_name is None:
            raise ValueError('model_name is required for GeminiCompatibleLitellmProvider')
        return GeminiCompatibleLitellmModel(model=model_name)
