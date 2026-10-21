import csv
import logging
from typing import Any

from drbode_core.data.base_loader import BaseLoader, DataItem
from drbode_core.data.http_cache import resolve_cached_path

logger = logging.getLogger(__name__)

DEFAULT_PERUMEDQA_URL = (
    "https://raw.githubusercontent.com/rodrigo-carrillo/PeruMedQA/main/"
    "01.Datasets/combined_exam_dataset.csv"
)
_OPTION_LETTERS = "ABCDE"

# Report cells can hold long multi-line text; lift the CSV field-size ceiling
# (matches drbode_core.data.mrrate_loader's precedent for the same issue).
csv.field_size_limit(10**7)


class PeruMedQALoader(BaseLoader):
    """Loads PeruMedQA, a combined bank of Peruvian medical exam questions.

    The source is a single CSV with no train/test division (it's an exam
    question bank, not a benchmark split into train/test); the ``split``
    argument is accepted for interface consistency with other loaders but
    has no effect here — the full set is always returned.
    """

    def __init__(
        self,
        dataset_path: str = DEFAULT_PERUMEDQA_URL,
        split: str = "test",
    ) -> None:
        """Initialize the PeruMedQA loader.

        Args:
            dataset_path: A local CSV path, or an ``http(s)://`` URL (the
                public raw CSV by default).
            split: Unused; PeruMedQA has no predefined splits.
        """
        super().__init__(dataset_path=dataset_path, split=split)

    def _load_data(self, split: str, **kwargs: Any) -> list[DataItem]:
        """Load and normalize the PeruMedQA CSV.

        Args:
            split: Unused; PeruMedQA has no predefined splits.
            **kwargs: Reserved for future loader options.

        Returns:
            Normalized multiple-choice records.
        """
        logger.info("Loading PeruMedQA dataset from %s", self.dataset_path)
        csv_path = resolve_cached_path(self.dataset_path)

        items: list[DataItem] = []
        skipped = 0
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            for index, row in enumerate(csv.DictReader(handle)):
                item = _normalize_row(row, index)
                if item is None:
                    skipped += 1
                    continue
                items.append(item)

        if skipped:
            logger.info("Skipped %d malformed PeruMedQA row(s)", skipped)
        return items


def _normalize_row(row: dict[str, Any], index: int) -> DataItem | None:
    """Normalize one PeruMedQA row, or return ``None`` if it's malformed."""
    choices: dict[str, str] = {}
    for letter in _OPTION_LETTERS:
        text = (row.get(f"option_{letter}") or "").strip()
        if text:
            choices[letter] = text

    answer = (row.get("correct_answer") or "").strip().upper()
    question = (row.get("questions") or "").strip()
    if not question or not choices or answer not in choices:
        return None

    return {
        "id": index,
        "task_type": "mcqa",
        "question": question,
        "choices": choices,
        "answer": answer,
        "metadata": {
            "dataset": "perumedqa",
            "specialty": (row.get("source_file") or "").strip(),
            "exam_year": (row.get("year") or "").strip(),
        },
    }
