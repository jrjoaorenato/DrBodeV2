from abc import ABC, abstractmethod
from typing import Any


class BaseModel(ABC):
    @abstractmethod
    def predict_probs(self, texts: list[str]) -> Any:
        """
        For a list of input texts, returns the probability distribution
        over the vocabulary for the next token.
        """
        pass

    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int,
        do_sample: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> str:
        """
        For a single prompt string, generates a continuation of the text.
        """
        pass
