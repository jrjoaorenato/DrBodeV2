import json
import logging
import zipfile
from typing import Any

from huggingface_hub import hf_hub_download

from drbode_core.data.base_loader import BaseLoader, DataItem

logger = logging.getLogger(__name__)

# The qanastek/frenchmedmcqa HF dataset repo is itself a loading script that
# fetches the actual data from this separate repo.
_DATA_REPO_ID = "DEFT-2023/DEFT2023"
_ZIP_FILENAME = "DEFT-2023-FULL.zip"
_SPLIT_FILENAMES = {
    "train": "train.json",
    "validation": "dev.json",
    "test": "test.json",
}
_ANSWER_KEYS = ("a", "b", "c", "d", "e")


class FrenchMedMCQALoader(BaseLoader):
    """Loads FrenchMedMCQA, filtered to single-correct-answer questions.

    FrenchMedMCQA is a multi-select MCQA dataset (1-5 correct answers per
    question); drbode_eval's MCQA pipeline (prompt, parser, scoring) only
    supports single-letter answers. This loader keeps only the subset of
    questions with exactly one correct answer (roughly half of the test
    split) so results stay compatible with every other MCQA dataset here.

    Like HEAD-QA, this is an HF loading-script dataset that
    ``datasets>=3`` no longer executes, so the underlying zip is downloaded
    and parsed directly instead of using ``datasets.load_dataset``.
    """

    def __init__(
        self,
        dataset_path: str = "qanastek/frenchmedmcqa",
        split: str = "test",
    ) -> None:
        """Initialize the FrenchMedMCQA loader.

        Args:
            dataset_path: Conventional dataset identifier used for logging
                (the actual zip is fetched from ``DEFT-2023/DEFT2023``).
            split: One of ``train``, ``validation``, ``test``.
        """
        super().__init__(dataset_path=dataset_path, split=split)

    def _load_data(self, split: str, **kwargs: Any) -> list[DataItem]:
        """Download the FrenchMedMCQA zip and normalize single-answer rows.

        Args:
            split: Dataset split (``train``/``validation``/``test``).
            **kwargs: Reserved for future loader options.

        Returns:
            Normalized multiple-choice records with exactly one correct
            answer each.

        Raises:
            ValueError: If ``split`` is not a recognized split name.
        """
        if split not in _SPLIT_FILENAMES:
            raise ValueError(f"Unsupported FrenchMedMCQA split: {split!r}")
        logger.info(
            "Loading FrenchMedMCQA dataset from %s [%s]", self.dataset_path, split
        )
        zip_path = hf_hub_download(
            repo_id=_DATA_REPO_ID,
            filename=_ZIP_FILENAME,
            repo_type="dataset",
        )
        with zipfile.ZipFile(zip_path) as archive:
            rows = json.loads(archive.read(_SPLIT_FILENAMES[split]))

        items: list[DataItem] = []
        skipped = 0
        for row in rows:
            correct_answers = row["correct_answers"]
            if len(correct_answers) != 1:
                skipped += 1
                continue
            items.append(_normalize_row(row, correct_answers[0]))

        if skipped:
            logger.info(
                "Skipped %d FrenchMedMCQA row(s) with multiple correct answers", skipped
            )
        return items


def _normalize_row(row: dict[str, Any], correct_letter: str) -> DataItem:
    """Normalize one single-answer FrenchMedMCQA row."""
    answers = row["answers"]
    choices = {
        key.upper(): str(answers[key]).strip()
        for key in _ANSWER_KEYS
        if answers.get(key)
    }
    answer = correct_letter.upper()
    if answer not in choices:
        raise ValueError(
            f"FrenchMedMCQA row {row.get('id')} has answer '{answer}' "
            "outside its options."
        )

    return {
        "id": row["id"],
        "task_type": "mcqa",
        "question": str(row["question"]).strip(),
        "choices": choices,
        "answer": answer,
        "metadata": {
            "dataset": "frenchmedmcqa",
            "subject_name": str(row.get("subject_name", "")),
        },
    }
