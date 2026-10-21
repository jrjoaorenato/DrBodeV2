import logging
from typing import Any

from datasets import load_dataset

from drbode_core.data.base_loader import BaseLoader, DataItem

logger = logging.getLogger(__name__)


class HealthQABRLoader(BaseLoader):
    """Loads HealthQA-BR multiple-choice questions from Hugging Face.

    The loader normalizes dataset rows into the common evaluation shape used by
    ``drbode_eval``. HealthQA-BR questions usually include answer alternatives in
    the question text itself, so ``choices`` is optional.
    """

    def __init__(
        self,
        dataset_path: str = "Larxel/healthqa-br",
        split: str = "train",
        exclude_sources: list[str] | None = None,
    ) -> None:
        """Initialize the loader.

        Args:
            dataset_path: Hugging Face dataset repository or local dataset path.
            split: Dataset split to load.
            exclude_sources: Optional source names to filter out.
        """
        self.exclude_sources = set(exclude_sources or ["Revalida"])
        super().__init__(dataset_path=dataset_path, split=split)

    def _load_data(self, split: str, **kwargs: Any) -> list[DataItem]:
        """Load and normalize HealthQA-BR records.

        Args:
            split: Dataset split.
            **kwargs: Reserved for future loader options.

        Returns:
            Normalized multiple-choice records.

        Raises:
            OSError: If the dataset cannot be loaded.
        """
        logger.info(
            "Loading HealthQA-BR dataset from %s [%s]",
            self.dataset_path,
            split,
        )
        try:
            dataset = load_dataset(self.dataset_path, split=split)
        except Exception as exc:
            raise OSError(
                f"Failed to load dataset '{self.dataset_path}' split '{split}'."
            ) from exc

        data_items: list[DataItem] = []
        for index, row in enumerate(dataset):
            source = str(row.get("source", "unknown"))
            if source in self.exclude_sources:
                continue
            data_items.append(
                {
                    "id": row.get("id", index),
                    "task_type": "mcqa",
                    "question": row.get("question", ""),
                    "choices": _extract_choices(row),
                    "answer": str(row.get("answer", "")).strip().upper(),
                    "metadata": {"source": source},
                }
            )
        return data_items


def _extract_choices(row: dict[str, Any]) -> dict[str, str] | None:
    """Extract choices from common HealthQA-BR-like row shapes.

    Args:
        row: Raw dataset row.

    Returns:
        A letter-to-text mapping when choices are present, otherwise ``None``.
    """
    if isinstance(row.get("choices"), dict):
        return {str(key).upper(): str(value) for key, value in row["choices"].items()}

    alternatives = row.get("alternatives") or row.get("alternativas")
    if isinstance(alternatives, dict):
        return {
            str(key).upper(): str(value)
            for key, value in alternatives.items()
            if value is not None
        }

    choices: dict[str, str] = {}
    for letter in "ABCDE":
        for key in (letter, letter.lower(), f"option_{letter.lower()}"):
            if key in row and row[key] is not None:
                choices[letter] = str(row[key])
                break
    return choices or None
