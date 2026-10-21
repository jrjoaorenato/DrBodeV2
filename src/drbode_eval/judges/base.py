from __future__ import annotations

import json
import logging
import re
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from drbode_core.prompts.manager import PromptManager
from drbode_eval.config import JudgeConfig

logger = logging.getLogger(__name__)

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


class JudgeResult(BaseModel):
    """Outcome of judging a single discursive answer."""

    model_config = ConfigDict(extra="forbid")

    score: float
    reason: str
    success: bool


@runtime_checkable
class Judge(Protocol):
    """Scores a model answer against a reference for one discursive question."""

    def score(self, question: str, reference: str, answer: str) -> JudgeResult:
        """Return a normalized 0..1 correctness score with a justification."""


class BaseLLMJudge:
    """Shared LLM-judge logic: render prompt, call provider, parse JSON.

    Subclasses implement :meth:`_complete` for a specific provider. All provider
    and parse errors are swallowed into a ``success=False`` result so a single
    bad call never aborts a whole evaluation run (the legacy GEval pipeline died
    on ``insufficient_quota``; here the failure is recorded per item instead).
    """

    def __init__(self, config: JudgeConfig) -> None:
        """Initialize the judge from its configuration."""
        self.config = config
        self._manager = PromptManager(template_folder=str(config.template_folder))

    def _complete(self, prompt: str) -> str:
        """Return the raw text completion for ``prompt`` from the provider."""
        raise NotImplementedError

    def score(self, question: str, reference: str, answer: str) -> JudgeResult:
        """Render the judge prompt, call the provider, and parse the verdict."""
        prompt = self._manager.render(
            self.config.template_path,
            question=question,
            reference_answer=reference,
            model_answer=answer,
        )
        try:
            raw = self._complete(prompt)
        except Exception as exc:  # noqa: BLE001 - judge failures must not abort runs
            logger.warning("Judge call failed: %s", exc)
            return JudgeResult(
                score=0.0,
                reason=f"{type(exc).__name__}: {exc}",
                success=False,
            )
        return self._parse(raw)

    @staticmethod
    def _parse(raw: str) -> JudgeResult:
        """Parse a JSON verdict from the model, tolerating surrounding text."""
        match = _JSON_BLOCK.search(raw or "")
        if not match:
            return JudgeResult(
                score=0.0,
                reason=f"Could not parse judge output: {raw!r}",
                success=False,
            )
        try:
            payload = json.loads(match.group(0))
            score = float(payload["score"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            return JudgeResult(
                score=0.0,
                reason=f"Invalid judge JSON ({exc}): {raw!r}",
                success=False,
            )
        score = max(0.0, min(1.0, score))
        reason = str(payload.get("reason", "")).strip()
        return JudgeResult(score=score, reason=reason, success=True)
