import logging
from collections.abc import Mapping
from typing import Any

from datasets import load_dataset

from drbode_core.data.base_loader import BaseLoader, DataItem

logger = logging.getLogger(__name__)


class MedQALoader(BaseLoader):
    """Load and normalize MedQA multiple-choice questions."""

    def __init__(
        self,
        dataset_path: str = "openlifescienceai/medqa",
        split: str = "test",
    ) -> None:
        """Initialize the MedQA loader.

        Args:
            dataset_path: Hugging Face dataset repository or local dataset path.
            split: Dataset split to load.
        """
        super().__init__(dataset_path=dataset_path, split=split)

    def _load_data(self, split: str, **kwargs: Any) -> list[DataItem]:
        """Load MedQA records and convert them to the common MCQA shape.

        Args:
            split: Dataset split to load.
            **kwargs: Reserved for future loader options.

        Returns:
            Normalized multiple-choice records.

        Raises:
            OSError: If Hugging Face cannot load the requested dataset split.
            ValueError: If a dataset row does not match the expected schema.
        """
        logger.info("Loading MedQA dataset from %s [%s]", self.dataset_path, split)
        try:
            dataset = load_dataset(self.dataset_path, split=split)
        except Exception as exc:
            raise OSError(
                f"Failed to load dataset '{self.dataset_path}' split '{split}'."
            ) from exc

        return [self._normalize_row(row, index) for index, row in enumerate(dataset)]

    @staticmethod
    def _normalize_row(row: Mapping[str, Any], index: int) -> DataItem:
        """Normalize one nested MedQA row.

        Args:
            row: Raw row returned by the Hugging Face dataset.
            index: Zero-based row index used as a fallback identifier.

        Returns:
            A record compatible with the evaluation runner.

        Raises:
            ValueError: If required MedQA fields are missing or malformed.
        """
        data = _required_mapping(row, "data", index)
        options = _required_mapping(data, "Options", index)
        choices = {
            str(letter).strip().upper(): str(text).strip()
            for letter, text in options.items()
            if text is not None
        }
        if not choices:
            raise ValueError(f"MedQA row {index} has no answer options.")
        answer = _required_string(data, "Correct Option", index).upper()
        if answer not in choices:
            raise ValueError(
                f"MedQA row {index} has answer '{answer}' outside its options."
            )

        return {
            "id": row.get("id", index),
            "task_type": "mcqa",
            "question": _required_string(data, "Question", index),
            "choices": choices,
            "answer": answer,
            "metadata": {
                "dataset": "medqa",
                "subject_name": str(row.get("subject_name", "")),
                "correct_answer": _required_string(data, "Correct Answer", index),
            },
        }


def _required_mapping(
    source: Mapping[str, Any],
    field: str,
    row_index: int,
) -> Mapping[str, Any]:
    """Return a required mapping field from a MedQA row.

    Args:
        source: Mapping containing the requested field.
        field: Field name.
        row_index: Row index used in validation errors.

    Returns:
        The validated mapping value.

    Raises:
        ValueError: If the field is absent or is not a mapping.
    """
    value = source.get(field)
    if not isinstance(value, Mapping):
        raise ValueError(f"MedQA row {row_index} has invalid field '{field}'.")
    return value


def _required_string(
    source: Mapping[str, Any],
    field: str,
    row_index: int,
) -> str:
    """Return a required non-empty string field from a MedQA row.

    Args:
        source: Mapping containing the requested field.
        field: Field name.
        row_index: Row index used in validation errors.

    Returns:
        The stripped string value.

    Raises:
        ValueError: If the field is absent, non-string, or blank.
    """
    value = source.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"MedQA row {row_index} has invalid field '{field}'.")
    return value.strip()
