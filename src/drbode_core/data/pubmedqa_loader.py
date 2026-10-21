import logging
from collections.abc import Mapping, Sequence
from typing import Any

from datasets import load_dataset

from drbode_core.data.base_loader import BaseLoader, DataItem

logger = logging.getLogger(__name__)


class PubMedQALoader(BaseLoader):
    """Load and normalize PubMedQA yes/no/maybe multiple-choice questions."""

    def __init__(
        self,
        dataset_path: str = "openlifescienceai/pubmedqa",
        split: str = "test",
    ) -> None:
        """Initialize the PubMedQA loader.

        Args:
            dataset_path: Hugging Face dataset repository or local dataset path.
            split: Dataset split to load.
        """
        super().__init__(dataset_path=dataset_path, split=split)

    def _load_data(self, split: str, **kwargs: Any) -> list[DataItem]:
        """Load PubMedQA records and convert them to the common MCQA shape.

        Args:
            split: Dataset split to load.
            **kwargs: Reserved for future loader options.

        Returns:
            Normalized multiple-choice records.

        Raises:
            OSError: If Hugging Face cannot load the requested dataset split.
            ValueError: If a dataset row does not match the expected schema.
        """
        logger.info("Loading PubMedQA dataset from %s [%s]", self.dataset_path, split)
        try:
            dataset = load_dataset(self.dataset_path, split=split)
        except Exception as exc:
            raise OSError(
                f"Failed to load dataset '{self.dataset_path}' split '{split}'."
            ) from exc

        return [self._normalize_row(row, index) for index, row in enumerate(dataset)]

    @staticmethod
    def _normalize_row(row: Mapping[str, Any], index: int) -> DataItem:
        """Normalize one nested PubMedQA row.

        Args:
            row: Raw row returned by the Hugging Face dataset.
            index: Zero-based row index used as a fallback identifier.

        Returns:
            A record compatible with the evaluation runner.

        Raises:
            ValueError: If required PubMedQA fields are missing or malformed.
        """
        data = _required_mapping(row, "data", index)
        options = _required_mapping(data, "Options", index)
        choices = {
            str(letter).strip().upper(): str(text).strip()
            for letter, text in options.items()
            if text is not None
        }
        if not choices:
            raise ValueError(f"PubMedQA row {index} has no answer options.")

        answer = _required_string(data, "Correct Option", index).upper()
        if answer not in choices:
            raise ValueError(
                f"PubMedQA row {index} has answer '{answer}' outside its options."
            )

        context = _required_context(data, index)
        question = _required_string(data, "Question", index)

        return {
            "id": row.get("id", index),
            "task_type": "mcqa",
            "question": _format_question(context=context, question=question),
            "choices": choices,
            "answer": answer,
            "metadata": {
                "dataset": "pubmedqa",
                "correct_answer": _required_string(data, "Correct Answer", index),
                "long_answer": _optional_string(data.get("Long Answer")),
            },
        }


def _format_question(context: Sequence[str], question: str) -> str:
    """Join PubMedQA context passages and question into one prompt field.

    Args:
        context: Abstract passages that support the answer.
        question: Biomedical research question.

    Returns:
        A single string containing the context followed by the question.
    """
    context_text = "\n\n".join(context)
    return f"Context:\n{context_text}\n\nQuestion:\n{question}"


def _required_context(source: Mapping[str, Any], row_index: int) -> list[str]:
    """Return the required non-empty context passages from a PubMedQA row.

    Args:
        source: Mapping containing the PubMedQA ``Context`` field.
        row_index: Row index used in validation errors.

    Returns:
        Stripped context passages.

    Raises:
        ValueError: If the context is absent, malformed, or empty.
    """
    value = source.get("Context")
    if isinstance(value, str):
        passages = [value.strip()] if value.strip() else []
    elif isinstance(value, Sequence):
        passages = [
            passage.strip()
            for passage in value
            if isinstance(passage, str) and passage.strip()
        ]
    else:
        passages = []

    if not passages:
        raise ValueError(f"PubMedQA row {row_index} has invalid field 'Context'.")
    return passages


def _required_mapping(
    source: Mapping[str, Any],
    field: str,
    row_index: int,
) -> Mapping[str, Any]:
    """Return a required mapping field from a PubMedQA row.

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
        raise ValueError(f"PubMedQA row {row_index} has invalid field '{field}'.")
    return value


def _required_string(
    source: Mapping[str, Any],
    field: str,
    row_index: int,
) -> str:
    """Return a required non-empty string field from a PubMedQA row.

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
        raise ValueError(f"PubMedQA row {row_index} has invalid field '{field}'.")
    return value.strip()


def _optional_string(value: Any) -> str | None:
    """Return a stripped optional string value.

    Args:
        value: Candidate value.

    Returns:
        The stripped string when present, otherwise ``None``.
    """
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None
