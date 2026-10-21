import logging
from collections.abc import Mapping
from typing import Any, Literal

from datasets import load_dataset

from drbode_core.data.base_loader import BaseLoader, DataItem

logger = logging.getLogger(__name__)

MedExpQALanguage = Literal["en", "es", "fr", "it"]

_LANGUAGES: tuple[MedExpQALanguage, ...] = ("en", "es", "fr", "it")
_LETTERS = "ABCDE"


class MedExpQALoader(BaseLoader):
    """Loads MedExpQA multiple-choice medical exam questions.

    Unlike HEAD-QA and FrenchMedMCQA, MedExpQA is a plain parquet/JSON
    Hugging Face dataset (no loading script), so it loads through the
    ordinary ``datasets.load_dataset`` path with one config per language.
    """

    def __init__(
        self,
        dataset_path: str = "HiTZ/MedExpQA",
        split: str = "test",
        language: MedExpQALanguage = "en",
    ) -> None:
        """Initialize the MedExpQA loader.

        Args:
            dataset_path: Hugging Face dataset repository or local path.
            split: Dataset split to load (``train``/``validation``/``test``).
            language: One of ``en``, ``es``, ``fr``, ``it``.
        """
        if language not in _LANGUAGES:
            raise ValueError(f"Unsupported MedExpQA language: {language!r}")
        self.language = language
        super().__init__(dataset_path=dataset_path, split=split)

    def _load_data(self, split: str, **kwargs: Any) -> list[DataItem]:
        """Load MedExpQA records and convert them to the common MCQA shape.

        Args:
            split: Dataset split to load.
            **kwargs: Reserved for future loader options.

        Returns:
            Normalized multiple-choice records.

        Raises:
            OSError: If Hugging Face cannot load the requested dataset split.
        """
        logger.info(
            "Loading MedExpQA dataset from %s [%s, language=%s]",
            self.dataset_path,
            split,
            self.language,
        )
        try:
            dataset = load_dataset(self.dataset_path, self.language, split=split)
        except Exception as exc:
            raise OSError(
                f"Failed to load dataset '{self.dataset_path}' "
                f"config '{self.language}' split '{split}'."
            ) from exc

        return [self._normalize_row(row) for row in dataset]

    def _normalize_row(self, row: Mapping[str, Any]) -> DataItem:
        """Normalize one MedExpQA row.

        Args:
            row: Raw row returned by the Hugging Face dataset.

        Returns:
            A record compatible with the evaluation runner.

        Raises:
            ValueError: If required MedExpQA fields are missing or malformed.
        """
        options = row.get("options")
        if not isinstance(options, Mapping) or not options:
            raise ValueError(f"MedExpQA row {row.get('id')} has no options.")
        sorted_keys = sorted(options, key=int)
        if len(sorted_keys) > len(_LETTERS):
            raise ValueError(
                f"MedExpQA row {row.get('id')} has more than {len(_LETTERS)} options."
            )
        letter_by_key = dict(zip(sorted_keys, _LETTERS, strict=False))
        choices = {
            letter_by_key[key]: str(options[key]).strip()
            for key in sorted_keys
            if options[key]
        }

        correct_option = str(row.get("correct_option"))
        answer = letter_by_key.get(correct_option)
        if answer is None or answer not in choices:
            raise ValueError(
                f"MedExpQA row {row.get('id')} has correct_option "
                f"'{correct_option}' outside its options."
            )

        return {
            "id": row.get("id"),
            "task_type": "mcqa",
            "question": str(row.get("full_question", "")).strip(),
            "choices": choices,
            "answer": answer,
            "metadata": {
                "dataset": "medexpqa",
                "language": self.language,
                "type": str(row.get("type", "")),
                "year": row.get("year"),
            },
        }
