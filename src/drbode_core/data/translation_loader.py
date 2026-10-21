import logging
from pathlib import Path
from typing import Any, Literal

from datasets import load_dataset

from drbode_core.data.base_loader import BaseLoader, DataItem

logger = logging.getLogger(__name__)

TranslationDatasetName = Literal["flores", "opus", "wmt24biomed"]


class TranslationDatasetLoader(BaseLoader):
    """Loads EN to PT-BR translation datasets into normalized records."""

    def __init__(
        self,
        dataset_name: TranslationDatasetName,
        split: str = "test",
        source_file: str | Path | None = None,
        reference_file: str | Path | None = None,
    ) -> None:
        """Initialize the translation loader.

        Args:
            dataset_name: Supported dataset key.
            split: Dataset split for Hugging Face datasets.
            source_file: Source text file for file-based datasets.
            reference_file: Optional reference text file for file-based datasets.
        """
        self.dataset_name = dataset_name
        super().__init__(
            dataset_path=dataset_name,
            split=split,
            source_file=source_file,
            reference_file=reference_file,
        )

    def _load_data(
        self,
        split: str,
        source_file: str | Path | None = None,
        reference_file: str | Path | None = None,
        **kwargs: Any,
    ) -> list[DataItem]:
        """Load translation records.

        Args:
            split: Dataset split.
            source_file: Source file path for WMT24 biomedical data.
            reference_file: Optional reference file path.
            **kwargs: Reserved for future loader options.

        Returns:
            Normalized translation records.
        """
        if self.dataset_name == "flores":
            return self._load_flores(split)
        if self.dataset_name == "opus":
            return self._load_opus(split)
        if self.dataset_name == "wmt24biomed":
            return self._load_wmt24biomed(source_file, reference_file)
        raise ValueError(f"Unsupported translation dataset: {self.dataset_name}")

    def _load_flores(self, split: str) -> list[DataItem]:
        """Load FLORES+ English/Portuguese sentence pairs."""
        logger.info("Loading FLORES+ split %s", split)
        ds_src = load_dataset(
            "openlanguagedata/flores_plus", "eng_Latn", split=split, token=True
        )
        ds_tgt = load_dataset(
            "openlanguagedata/flores_plus", "por_Latn", split=split, token=True
        )
        targets = {row["id"]: row["text"] for row in ds_tgt}
        return [
            _translation_item(
                item_id=row["id"],
                source_text=row["text"],
                reference_text=targets.get(row["id"], ""),
                dataset_name="flores",
                source_language="en",
                target_language="pt-BR",
            )
            for row in ds_src
            if row["id"] in targets
        ]

    def _load_opus(self, split: str) -> list[DataItem]:
        """Load OPUS-100 EN/PT translation pairs."""
        logger.info("Loading OPUS-100 en-pt split %s", split)
        dataset = load_dataset("Helsinki-NLP/opus-100", "en-pt", split=split)
        return [
            _translation_item(
                item_id=index,
                source_text=row["translation"]["en"],
                reference_text=row["translation"]["pt"],
                dataset_name="opus",
                source_language="en",
                target_language="pt-BR",
            )
            for index, row in enumerate(dataset)
        ]

    def _load_wmt24biomed(
        self,
        source_file: str | Path | None,
        reference_file: str | Path | None,
    ) -> list[DataItem]:
        """Load WMT24 biomedical lines from local files."""
        if source_file is None:
            raise ValueError("source_file is required for wmt24biomed.")

        sources = _read_nonempty_lines(Path(source_file))
        references = (
            _read_nonempty_lines(Path(reference_file))
            if reference_file is not None
            else [""] * len(sources)
        )
        if len(sources) != len(references):
            limit = min(len(sources), len(references))
            logger.warning(
                "Source/reference counts differ (%d vs %d); truncating to %d.",
                len(sources),
                len(references),
                limit,
            )
            sources = sources[:limit]
            references = references[:limit]

        return [
            _translation_item(
                item_id=index,
                source_text=source,
                reference_text=reference,
                dataset_name="wmt24biomed",
                source_language="en",
                target_language="pt-BR",
            )
            for index, (source, reference) in enumerate(
                zip(sources, references, strict=True)
            )
        ]


def _translation_item(
    item_id: int | str,
    source_text: str,
    reference_text: str,
    dataset_name: str,
    source_language: str,
    target_language: str,
) -> DataItem:
    """Build a normalized translation data item."""
    return {
        "id": item_id,
        "task_type": "translation",
        "source_text": source_text,
        "reference_text": reference_text,
        "metadata": {
            "dataset": dataset_name,
            "source_language": source_language,
            "target_language": target_language,
        },
    }


def _read_nonempty_lines(path: Path) -> list[str]:
    """Read non-empty text lines from ``path``."""
    return [
        line.rstrip("\n")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
