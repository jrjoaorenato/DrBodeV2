from __future__ import annotations

from drbode_core.config import load_model_inventory
from drbode_core.models.qwen_wrapper import QwenWrapper
from drbode_eval.config import JudgeConfig
from drbode_eval.judges.base import BaseLLMJudge


class LocalJudge(BaseLLMJudge):
    """LLM judge backed by a local HuggingFace model via ``QwenWrapper``.

    ``config.model`` is resolved as a model id in the inventory at
    ``config.inventory_path``. Useful for fully offline, no-API evaluation.
    """

    def __init__(self, config: JudgeConfig) -> None:
        """Load the local judge model from the configured inventory."""
        super().__init__(config)
        inventory = load_model_inventory(str(config.inventory_path))
        self._model = QwenWrapper(
            model_id=config.model,
            model_inventory=inventory,
            thinking_mode=False,
        )

    def _complete(self, prompt: str) -> str:
        return self._model.generate_text(
            prompt,
            max_new_tokens=self.config.max_tokens,
            do_sample=False,
        )
