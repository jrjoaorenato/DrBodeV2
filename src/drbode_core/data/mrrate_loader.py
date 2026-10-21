import csv
import logging
from pathlib import Path
from typing import Any

from drbode_core.data.base_loader import BaseLoader, DataItem

logger = logging.getLogger(__name__)

# Default structured report fields to translate, in clinical order.
DEFAULT_REPORT_FIELDS = (
    "clinical_information",
    "technique",
    "findings",
    "impression",
)

# Report cells can hold long multi-line text; lift the CSV field-size ceiling.
csv.field_size_limit(10**7)


class MRRateDatasetLoader(BaseLoader):
    """Loads the MRRate radiology-report dataset for EN -> PT-BR translation.

    The dataset directory contains ``splits.csv`` (mapping ``study_uid`` to a
    train/val/test split) and a ``reports/`` folder of per-batch CSVs keyed by
    ``study_uid`` with structured English fields (``clinical_information``,
    ``technique``, ``findings``, ``impression``). This loader emits one
    translation record per (study, field) pair so each field is translated
    independently and can be recombined later via ``study_uid``.

    There are no Portuguese references, so ``reference_text`` is empty and the
    dataset is intended for generation only (``drbode-eval generate``).
    """

    def __init__(
        self,
        dataset_path: str = "data/reports",
        split: str = "test",
        report_fields: list[str] | None = None,
    ) -> None:
        """Initialize the loader.

        Args:
            dataset_path: Base directory containing ``splits.csv`` and ``reports/``.
            split: Split to load (``train``/``val``/``test``), or ``all``.
            report_fields: Structured fields to translate; defaults to all four.
        """
        self.report_fields = (
            list(report_fields) if report_fields else list(DEFAULT_REPORT_FIELDS)
        )
        super().__init__(dataset_path=dataset_path, split=split)

    def _load_data(self, split: str, **kwargs: Any) -> list[DataItem]:
        """Load report-field records filtered by split."""
        base = Path(self.dataset_path)
        split_by_study = _read_report_splits(base / "splits.csv")
        selected = split.lower()
        reports_dir = base / "reports"
        if not reports_dir.is_dir():
            raise IOError(f"Reports directory not found: {reports_dir}")

        items: list[DataItem] = []
        for csv_path in sorted(reports_dir.glob("*.csv")):
            with csv_path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    study_uid = (row.get("study_uid") or "").strip()
                    if not study_uid:
                        continue
                    study_split = split_by_study.get(study_uid)
                    if selected != "all" and study_split != selected:
                        continue
                    for field in self.report_fields:
                        text = (row.get(field) or "").strip()
                        if not text:
                            continue
                        items.append(
                            _report_item(
                                study_uid=study_uid,
                                field=field,
                                source_text=text,
                                split=study_split,
                            )
                        )
        logger.info(
            "Loaded %d MRRate report-field records (split=%s) from %s",
            len(items),
            split,
            reports_dir,
        )
        return items


def _read_report_splits(splits_path: Path) -> dict[str, str]:
    """Map ``study_uid`` to its split from ``splits.csv``."""
    if not splits_path.is_file():
        raise IOError(f"splits.csv not found: {splits_path}")
    mapping: dict[str, str] = {}
    with splits_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            study_uid = (row.get("study_uid") or "").strip()
            if study_uid:
                mapping[study_uid] = (row.get("split") or "").strip().lower()
    return mapping


def _report_item(
    study_uid: str,
    field: str,
    source_text: str,
    split: str | None,
) -> DataItem:
    """Build a normalized MRRate translation record for one (study, field)."""
    return {
        "id": f"{study_uid}::{field}",
        "task_type": "translation",
        "source_text": source_text,
        "reference_text": "",
        "metadata": {
            "dataset": "mrrate",
            "study_uid": study_uid,
            "field": field,
            "split": split,
            "source_language": "en",
            "target_language": "pt-BR",
        },
    }
