import json
import logging
import zipfile
from typing import Any, Literal

from huggingface_hub import hf_hub_download

from drbode_core.data.base_loader import BaseLoader, DataItem

logger = logging.getLogger(__name__)

HeadQALanguage = Literal["en", "es"]

_ZIP_FILENAME = "data/head-qa-es-en-pdfs.zip"
_LANGUAGE_DIRS: dict[HeadQALanguage, str] = {"es": "HEAD", "en": "HEAD_EN"}
_LETTERS = "ABCDE"


class HeadQALoader(BaseLoader):
    """Loads HEAD-QA (Spanish healthcare exam) multiple-choice questions.

    HEAD-QA is distributed on the Hugging Face Hub as a loading-script
    dataset (``head_qa.py``), which ``datasets>=3`` no longer executes. This
    loader downloads the underlying zip directly via ``huggingface_hub`` and
    parses its JSON exam files itself instead of using
    ``datasets.load_dataset``.

    A small fraction of questions (~2.4% of the English test split)
    reference an exam image the question text alone doesn't fully specify;
    those are kept as text-only items rather than dropped.
    """

    def __init__(
        self,
        dataset_path: str = "dvilares/head_qa",
        split: str = "test",
        language: HeadQALanguage = "en",
    ) -> None:
        """Initialize the HEAD-QA loader.

        Args:
            dataset_path: Hugging Face dataset repository holding the zip.
            split: One of ``train``, ``dev``, ``test`` (HEAD-QA has no
                split named ``validation``).
            language: ``en`` or ``es``.
        """
        if language not in _LANGUAGE_DIRS:
            raise ValueError(f"Unsupported HEAD-QA language: {language!r}")
        self.language = language
        super().__init__(dataset_path=dataset_path, split=split)

    def _load_data(self, split: str, **kwargs: Any) -> list[DataItem]:
        """Download the HEAD-QA zip and normalize the requested split.

        Args:
            split: Dataset split (``train``/``dev``/``test``).
            **kwargs: Reserved for future loader options.

        Returns:
            Normalized multiple-choice records.
        """
        logger.info(
            "Loading HEAD-QA dataset from %s [%s, language=%s]",
            self.dataset_path,
            split,
            self.language,
        )
        zip_path = hf_hub_download(
            repo_id=self.dataset_path,
            filename=_ZIP_FILENAME,
            repo_type="dataset",
        )
        dir_name = _LANGUAGE_DIRS[self.language]
        member = f"{dir_name}/{split}_{dir_name}.json"
        with zipfile.ZipFile(zip_path) as archive:
            payload = json.loads(archive.read(member))

        items: list[DataItem] = []
        for exam in payload["exams"].values():
            name = str(exam["name"]).strip()
            year = str(exam["year"]).strip()
            category = str(exam["category"]).strip()
            for question in exam["data"]:
                items.append(
                    _normalize_question(
                        question=question,
                        exam_name=name,
                        year=year,
                        category=category,
                        language=self.language,
                    )
                )
        return items


def _normalize_question(
    question: dict[str, Any],
    exam_name: str,
    year: str,
    category: str,
    language: str,
) -> DataItem:
    """Normalize one HEAD-QA question into the common MCQA shape."""
    answers = sorted(question["answers"], key=lambda answer: int(answer["aid"]))
    if len(answers) > len(_LETTERS):
        raise ValueError(
            f"HEAD-QA question {question.get('qid')} has more than "
            f"{len(_LETTERS)} answers."
        )
    letter_by_aid = {
        int(answer["aid"]): letter
        for letter, answer in zip(_LETTERS, answers, strict=False)
    }
    choices = {
        letter_by_aid[int(answer["aid"])]: str(answer["atext"]).strip()
        for answer in answers
    }
    answer = letter_by_aid[int(question["ra"])]

    return {
        "id": f"{exam_name}_{question['qid']}",
        "task_type": "mcqa",
        "question": str(question["qtext"]).strip(),
        "choices": choices,
        "answer": answer,
        "metadata": {
            "dataset": "headqa",
            "language": language,
            "category": category,
            "year": year,
            "exam": exam_name,
            "has_image": bool(question.get("image")),
        },
    }
