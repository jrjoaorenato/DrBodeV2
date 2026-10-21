import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

from drbode_core.data.base_loader import BaseLoader, DataItem

logger = logging.getLogger(__name__)


class DiscursiveLoader(BaseLoader):
    """Loads a discursive (open-ended) medical exam dataset from a local JSON file.

    Each record carries a free-text question (``enunciado``) and a free-text gold
    answer (``resposta``); there are no multiple-choice options. The gold answer
    is exposed verbatim as ``reference_text`` so the generation runner does not
    uppercase or otherwise normalize it the way it does MCQA letter answers.
    """

    _COL_ORIGIN = "origem"
    _COL_EXAM = "prova"
    _COL_NUMBER = "numero"
    _COL_QUESTION = "enunciado"
    _COL_ANSWER = "resposta"
    _COL_HAS_IMG = "contains_img"
    _COL_IMG_PATH = "img_path"
    _COL_IMG_DESC = "img_description"

    def __init__(
        self,
        dataset_path: str = "data/drbodebench-discursivo.json",
        split: str = "train",
    ) -> None:
        """Initialize the loader.

        Args:
            dataset_path: Path to a local JSON file holding a list of records.
            split: Accepted for interface parity; unused for local JSON files.
        """
        super().__init__(dataset_path=dataset_path, split=split)

        self.id_to_index_map: Dict[Tuple, int] = {
            tuple(item["id"]): i for i, item in enumerate(self._data)
        }

    def _load_data(self, split: str, **kwargs: Any) -> List[DataItem]:
        """Load and normalize the discursive dataset from a local JSON file."""
        path = Path(self.dataset_path)
        logger.info("Loading discursive dataset from %s", path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise IOError(
                f"Failed to read discursive dataset '{path}'. "
                f"Original error: {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Discursive dataset '{path}' is not valid JSON: {exc}"
            ) from exc

        if not isinstance(raw, list):
            raise ValueError("Discursive dataset must be a JSON list of records.")

        return [
            {
                "id": (
                    row[self._COL_ORIGIN],
                    row[self._COL_EXAM],
                    row[self._COL_NUMBER],
                ),
                "task_type": "discursive",
                "question": row[self._COL_QUESTION],
                "reference_text": str(row[self._COL_ANSWER]),
                "metadata": {
                    "question": row[self._COL_QUESTION],
                    "origem": row[self._COL_ORIGIN],
                    "prova": row[self._COL_EXAM],
                    "numero": row[self._COL_NUMBER],
                    "contains_img": row.get(self._COL_HAS_IMG, False),
                    "img_path": row.get(self._COL_IMG_PATH),
                    "img_description": row.get(self._COL_IMG_DESC),
                },
            }
            for row in raw
        ]

    def get_by_id(self, item_id: Tuple[str, int, int]) -> DataItem:
        """Retrieve a single data item by its composite ``(origem, prova, numero)`` ID."""
        index = self.id_to_index_map.get(item_id)
        if index is None:
            raise KeyError(f"Item with composite ID '{item_id}' not found.")
        return self[index]
