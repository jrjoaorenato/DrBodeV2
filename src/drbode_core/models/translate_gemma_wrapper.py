import logging
from typing import Any

import torch
from transformers import pipeline

from drbode_core.models.base_model import BaseModel

logger = logging.getLogger(__name__)


_DEFAULT_SOURCE_LANG = "en"
_DEFAULT_TARGET_LANG = "pt-BR"


class TranslateGemmaWrapper(BaseModel):
    def __init__(
        self,
        model_id: str,
        model_inventory: dict[str, Any],
        device: str | None = None,
    ):
        """
        Wrapper for the TranslateGemma model family.

        Args:
            model_id (str): The unique ID of the model from the model inventory.
            model_inventory (Dict[str, Any]): The full model inventory dictionary.
            device (str | None, optional): The device to run on ('cuda', 'cpu').
                If None, it will auto-detect and use GPU if available.
                Defaults to None.
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model_id = model_id
        self.model_inventory = model_inventory

        self._pipe = None

        self._load_model()

    def _load_model(self) -> None:
        "Loads the TranslateGemma pipeline from the model inventory."
        if self.model_id not in self.model_inventory:
            raise ValueError(f"Model ID '{self.model_id}' not found inventory.")

        model_path = self.model_inventory[self.model_id]["path"]

        logger.info(f"Loading TranslateGemma pipeline from '{model_path}'")

        self._pipe = pipeline(
            "image-text-to-text",
            model=model_path,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )

        logger.info("TranslateGemma pipeline ready.")

    def generate_text(
        self,
        prompt: str | list[dict],
        max_new_tokens: int = 512,
        do_sample: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        source_lang_code: str = _DEFAULT_SOURCE_LANG,
        target_lang_code: str = _DEFAULT_TARGET_LANG,
    ) -> str:
        """Generates a translation for the given input.

        Args:
            prompt: Either a plain string to be translated.
            max_new_tokens: Maximum number of tokens to generate.
            do_sample: Whether to sample during generation.
            temperature: Optional sampling temperature.
            top_p: Optional nucleus sampling threshold.
            source_lang_code: BCP-47 code of the source language.
                Defaults to 'en'.
            target_lang_code: BCP-47 code of the target language.
                Defaults to 'pt-BR'.

        Returns:
            The translated string, or 'ERROR' if generation fails.
        """
        if self._pipe is None:
            raise RuntimeError("Pipeline not loaded. Call _load_model() first.")

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "source_lang_code": source_lang_code,
                        "target_lang_code": target_lang_code,
                        "text": prompt.strip(),
                    }
                ],
            }
        ]

        try:
            generation_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
            }
            if do_sample:
                if temperature is not None:
                    generation_kwargs["temperature"] = temperature
                if top_p is not None:
                    generation_kwargs["top_p"] = top_p
            output = self._pipe(
                text=messages,
                **generation_kwargs,
            )
            return output[0]["generated_text"][-1]["content"].strip()
        except Exception:
            logger.exception(
                "TranslateGemma generation failed for model '%s'.", self.model_id
            )
            return "ERROR"

    def predict_probs(self, texts: list[str]) -> Any:
        """Not supported for TranslateGemma.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "predict_probs is not supported for TranslateGemma. "
            "The pipeline interface does not expose per-token logits."
        )
