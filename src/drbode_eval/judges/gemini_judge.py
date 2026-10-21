from __future__ import annotations

import os

from drbode_eval.config import JudgeConfig
from drbode_eval.judges.base import BaseLLMJudge


class GeminiJudge(BaseLLMJudge):
    """LLM judge backed by Google Gemini via the google-genai SDK."""

    def __init__(self, config: JudgeConfig) -> None:
        """Initialize the Gemini client from the configured API-key env var."""
        super().__init__(config)
        api_key = os.environ.get(config.api_key_env)
        if not api_key:
            raise ValueError(
                f"Gemini judge requires the '{config.api_key_env}' environment "
                "variable to be set."
            )
        from google import genai

        self._client = genai.Client(api_key=api_key)

    def _complete(self, prompt: str) -> str:
        from google.genai import types

        response = self._client.models.generate_content(
            model=self.config.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=self.config.max_tokens,
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        return response.text or ""
