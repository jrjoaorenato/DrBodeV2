import logging

import pandas as pd
from datasets import load_from_disk

from drbode_core.data.base_loader import BaseLoader, DataItem

logger = logging.getLogger(__name__)


class DeliriumDatasetLoader(BaseLoader):
    """
    Loads data for the Delirium project, supporting both Classification
    and NER tasks.
    """

    def __init__(self, dataset_path: str, task: str) -> None:
        """
        Initializes the loader for a specific task.

        Args:
            dataset_path: Path to the dataset file or directory.
            task: The task type, either 'classification' or 'ner'.
        """
        if task not in ["classification", "ner"]:
            raise ValueError("Task must be either 'classification' or 'ner'.")
        self.task = task
        super().__init__(dataset_path=dataset_path, task=task)

    def _load_data(self, task: str, **kwargs: object) -> list[DataItem]:
        """Loads and processes data based on the specified task."""
        logger.info(
            f"Loading Delirium dataset for task: '{task}' from '{self.dataset_path}'..."
        )
        if task == "classification":
            return self._load_classification_data()
        elif task == "ner":
            return self._load_ner_data()
        return []

    def _load_classification_data(self) -> list[DataItem]:
        """Loads and formats the data for the multi-label classification task."""
        df = pd.read_csv(self.dataset_path)

        # Convert label string to list
        df["Extracted Labels"] = df["Extracted Labels"].apply(
            lambda x: x.strip("[]").replace("'", "").split(", ")
        )
        df["Extracted Labels"] = df["Extracted Labels"].apply(
            lambda labels: [label for label in labels if label]
        )

        dataset = []
        for _, row in df.iterrows():
            dataset.append(
                {
                    "id": row["idx"],
                    "text": row["text"],
                    "labels": row["Extracted Labels"],
                }
            )
        return dataset

    def _load_ner_data(self) -> list[DataItem]:
        """Loads and formats the data for the NER task."""
        hf_dataset = load_from_disk(self.dataset_path)
        labels_map = hf_dataset.features["entities"].feature["label"].names

        dataset = []
        for item in hf_dataset:
            text = item["text"]
            entities_data = item["entities"]
            ground_truth_entities = []

            for i in range(len(entities_data["start"])):
                entity = {
                    "text": text[entities_data["start"][i] : entities_data["end"][i]],
                    "label": labels_map[entities_data["label"][i]],
                    "start": entities_data["start"][i],
                    "end": entities_data["end"][i],
                }
                ground_truth_entities.append(entity)

            dataset.append(
                {"id": item["id"], "text": text, "entities": ground_truth_entities}
            )
        return dataset
