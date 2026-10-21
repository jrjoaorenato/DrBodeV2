import logging
from collections import Counter
from typing import Dict, List, Tuple

from datasets import load_dataset

from drbode_core.data.base_loader import BaseLoader, DataItem

logger = logging.getLogger(__name__)


class DrBodeBenchLoader(BaseLoader):
    """
    Loads data from the DrBodeBench dataset, which contains multiple-choice
    medical exam questions.
    """

    _COL_ORIGIN = "origem"
    _COL_EXAM = "prova"
    _COL_NUMBER = "numero"
    _COL_QUESTION = "enunciado"
    _COL_CHOICES = "alternativas"
    _COL_ANSWER = "resposta"
    _COL_HAS_IMG = "contains_img"
    _COL_IMG_DESC = "img_description"

    def __init__(
        self, dataset_path: str = "recogna-nlp/drbodebench", split: str = "train"
    ):
        """
        Initializes the loader. The dataset_path is the Hugging Face repo name.
        """
        super().__init__(dataset_path=dataset_path, split=split)

        # We also create a map for quick lookup by the original composite ID
        self.id_to_index_map: Dict[Tuple, int] = {
            tuple(item["id"]): i for i, item in enumerate(self._data)
        }

    def _load_data(self, split: str, **kwargs) -> List[DataItem]:
        """Loads and processes the DrBodeBench dataset from Hugging Face."""
        logger.info("Loading DrBodeBench Dataset...")
        try:
            dataset = load_dataset(self.dataset_path, split=split)
        except Exception as e:
            raise IOError(
                f"Failed to load dataset '{self.dataset_path}'. "
                f"Check path and network connection. Original error: {e}"
            ) from e

        # (origem, prova, numero) is not always unique: some exam sittings
        # (e.g. INEP runs two applications a year but both are labelled with
        # just the year) reuse the same triple for genuinely different
        # questions. Disambiguate only the colliding triples with a trailing
        # occurrence index so every item keeps a stable, unique id while
        # untouched items keep their original 3-tuple id.
        rows = list(dataset)
        key_counts = Counter(
            (row[self._COL_ORIGIN], row[self._COL_EXAM], row[self._COL_NUMBER])
            for row in rows
        )
        occurrence_seen: Dict[Tuple, int] = {}

        data_items = []
        for row in rows:
            key = (
                row[self._COL_ORIGIN],
                row[self._COL_EXAM],
                row[self._COL_NUMBER],
            )
            if key_counts[key] > 1:
                occurrence = occurrence_seen.get(key, 0)
                occurrence_seen[key] = occurrence + 1
                item_id: Tuple = (*key, occurrence)
            else:
                item_id = key

            data_items.append(
                {
                    "id": item_id,
                    "question": row[self._COL_QUESTION],
                    "choices": row[self._COL_CHOICES],
                    "answer": row[self._COL_ANSWER],
                    "metadata": {
                        "contains_img": row[self._COL_HAS_IMG],
                        "img_description": row[self._COL_IMG_DESC],
                    },
                }
            )
        return data_items

    def get_by_id(self, item_id: Tuple) -> DataItem:
        """
        Retrieves a single data item by its unique composite ID.
        """
        index = self.id_to_index_map.get(item_id)
        if index is None:
            raise KeyError(f"Item with composite ID '{item_id}' not found.")
        return self[index]
