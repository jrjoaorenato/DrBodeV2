from abc import ABC, abstractmethod
from typing import Any

from torch.utils.data import Dataset

DataItem = dict[str, Any]


class BaseLoader(Dataset, ABC):
    """
    Abstract base class for all dataset loaders.

    Inherits from torch.utils.data.Dataset to ensure compatibility with
    standard ML pipelines and DataLoader utilities.
    """

    def __init__(self, dataset_path: str, **kwargs: Any) -> None:
        self.dataset_path = dataset_path
        self._data: list[DataItem] = self._load_data(**kwargs)

    @abstractmethod
    def _load_data(self, **kwargs: Any) -> list[DataItem]:
        """Load and parse dataset records.

        Returns:
            Structured dataset items.
        """
        raise NotImplementedError

    def __len__(self) -> int:
        """Returns the total number of items in the dataset."""
        return len(self._data)

    def __getitem__(self, index: int) -> DataItem:
        """Retrieves a single structured DataItem by its numerical index."""
        return self._data[index]
