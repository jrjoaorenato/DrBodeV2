from __future__ import annotations

import os

from drbode_eval.config import JudgeConfig
from drbode_eval.judges.base import BaseLLMJudge


class OpenAIJudge(BaseLLMJudge):
    """LLM judge backed by the OpenAI Chat Completions API."""

    def __init__(self, config: JudgeConfig) -> None:
        """Initialize the OpenAI client from the configured API-key env var."""
        super().__init__(config)
        api_key = os.environ.get(config.api_key_env)
        if not api_key:
            raise ValueError(
                f"OpenAI judge requires the '{config.api_key_env}' environment "
                "variable to be set."
            )
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)

    def _complete(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.config.max_tokens,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content or ""
