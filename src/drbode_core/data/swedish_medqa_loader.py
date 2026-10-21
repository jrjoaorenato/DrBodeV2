import json
import logging
from typing import Any

from drbode_core.data.base_loader import BaseLoader, DataItem
from drbode_core.data.http_cache import resolve_cached_path

logger = logging.getLogger(__name__)

DEFAULT_SWEDISH_MEDQA_URL = (
    "https://raw.githubusercontent.com/BirgerMoell/swedish-medical-benchmark/"
    "main/benchmarks/medqa-swe/medqa_swe.json"
)


class SwedishMedQALoader(BaseLoader):
    """Loads medqa-swe, the Swedish MedQA-style question bank.

    ``swedish-medical-benchmark`` bundles several sub-benchmarks; this loader
    targets ``benchmarks/medqa-swe/medqa_swe.json`` specifically, the one
    formatted as a standard MedQA-style MCQA set. The source is a single
    file with no train/test division; the ``split`` argument is accepted for
    interface consistency with other loaders but has no effect here.
    """

    def __init__(
        self,
        dataset_path: str = DEFAULT_SWEDISH_MEDQA_URL,
        split: str = "test",
    ) -> None:
        """Initialize the Swedish MedQA loader.

        Args:
            dataset_path: A local JSON path, or an ``http(s)://`` URL (the
                public raw JSON by default).
            split: Unused; medqa-swe has no predefined splits.
        """
        super().__init__(dataset_path=dataset_path, split=split)

    def _load_data(self, split: str, **kwargs: Any) -> list[DataItem]:
        """Load and normalize the medqa-swe question bank.

        Args:
            split: Unused; medqa-swe has no predefined splits.
            **kwargs: Reserved for future loader options.

        Returns:
            Normalized multiple-choice records.
        """
        logger.info("Loading medqa-swe dataset from %s", self.dataset_path)
        json_path = resolve_cached_path(self.dataset_path)
        payload = json.loads(json_path.read_text(encoding="utf-8"))

        items: list[DataItem] = []
        skipped = 0
        for index, question in enumerate(payload["questions"]):
            item = _normalize_question(question, index)
            if item is None:
                skipped += 1
                continue
            items.append(item)

        if skipped:
            logger.info("Skipped %d malformed medqa-swe row(s)", skipped)
        return items


def _normalize_question(question: dict[str, Any], index: int) -> DataItem | None:
    """Normalize one medqa-swe question, or ``None`` if it's malformed."""
    choices: dict[str, str] = {}
    for option in question.get("options", []):
        letter, separator, text = str(option).partition(":")
        letter = letter.strip().upper()
        text = text.strip()
        if separator and letter and text:
            choices[letter] = text

    answer = str(question.get("answer", "")).strip().upper()
    text = str(question.get("question", "")).strip()
    if not text or not choices or answer not in choices:
        return None

    return {
        "id": index,
        "task_type": "mcqa",
        "question": text,
        "choices": choices,
        "answer": answer,
        "metadata": {
            "dataset": "medqa_swe",
            "part": str(question.get("part", "")),
            "date": str(question.get("date", "")),
        },
    }
