from __future__ import annotations

from drbode_eval.config import JudgeConfig
from drbode_eval.judges.base import Judge


def build_judge(config: JudgeConfig) -> Judge:
    """Construct a judge for the configured provider.

    To add Anthropic/Claude as a judge: create ``anthropic_judge.py`` with an
    ``AnthropicJudge(BaseLLMJudge)`` implementing ``_complete`` via the
    ``anthropic`` SDK (add it to project dependencies), then register it below.

    Args:
        config: Judge configuration.

    Returns:
        A ready-to-use judge instance.

    Raises:
        ValueError: If the provider is not supported.
    """
    if config.provider == "openai":
        from drbode_eval.judges.openai_judge import OpenAIJudge

        return OpenAIJudge(config)
    if config.provider == "gemini":
        from drbode_eval.judges.gemini_judge import GeminiJudge

        return GeminiJudge(config)
    if config.provider == "local":
        from drbode_eval.judges.local_judge import LocalJudge

        return LocalJudge(config)
    raise ValueError(f"Unsupported judge provider: {config.provider}")
