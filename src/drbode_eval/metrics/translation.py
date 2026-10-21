from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any, Protocol

import numpy as np

_UNSET_MODEL_MAX_LENGTH = int(1e30)
_FALLBACK_MODEL_MAX_LENGTH = 512


@contextlib.contextmanager
def _patched_tokenizer_max_length() -> Iterator[None]:
    """Work around a bert_score/transformers bug for tokenizers with no
    declared ``model_max_length`` (falls back to a huge sentinel that
    overflows bert_score's truncation call). Patches
    ``AutoTokenizer.from_pretrained`` for the duration of the block so any
    tokenizer it constructs (including ones bert_score builds internally)
    gets a sane ``model_max_length`` instead of the sentinel.
    """
    from transformers import AutoTokenizer

    original_from_pretrained = AutoTokenizer.from_pretrained

    def patched_from_pretrained(*args: Any, **kwargs: Any) -> Any:
        tokenizer = original_from_pretrained(*args, **kwargs)
        if getattr(tokenizer, "model_max_length", 0) >= _UNSET_MODEL_MAX_LENGTH:
            tokenizer.model_max_length = _FALLBACK_MODEL_MAX_LENGTH
        return tokenizer

    AutoTokenizer.from_pretrained = patched_from_pretrained
    try:
        yield
    finally:
        AutoTokenizer.from_pretrained = original_from_pretrained


class MetricComputer(Protocol):
    """Protocol for metric objects with an ``evaluate``-style compute method."""

    def compute(self, **kwargs: Any) -> dict[str, Any]:
        """Compute a metric result."""


def corpus_bleu(
    predictions: list[str],
    references: list[str],
    metric: MetricComputer,
) -> float:
    """Compute corpus BLEU using an injected metric implementation."""
    result = metric.compute(
        predictions=predictions,
        references=[[reference] for reference in references],
    )
    return float(result["score"])


def corpus_chrf(
    predictions: list[str],
    references: list[str],
    metric: MetricComputer,
) -> float:
    """Compute corpus chrF using an injected metric implementation."""
    result = metric.compute(
        predictions=predictions,
        references=[[reference] for reference in references],
    )
    return float(result["score"])


def sentence_scores(
    predictions: list[str],
    references: list[str],
    metric: MetricComputer,
) -> list[float]:
    """Compute sentence-level scores using an injected corpus metric."""
    return [
        float(metric.compute(predictions=[pred], references=[[ref]])["score"])
        for pred, ref in zip(predictions, references, strict=True)
    ]


def bertscore_f1(
    predictions: list[str],
    references: list[str],
    metric: MetricComputer,
    model_type: str,
    num_layers: int,
) -> list[float]:
    """Compute BERTScore F1 values using an injected metric implementation."""
    with _patched_tokenizer_max_length():
        result = metric.compute(
            predictions=predictions,
            references=references,
            model_type=model_type,
            num_layers=num_layers,
            idf=True,
            batch_size=16,
            rescale_with_baseline=False,
            lang="pt",
        )
    return [float(score) for score in result["f1"]]


def comet_scores(
    predictions: list[str],
    references: list[str],
    sources: list[str],
    metric: MetricComputer,
) -> list[float]:
    """Compute COMET scores using an injected metric implementation."""
    result = metric.compute(
        predictions=predictions,
        references=references,
        sources=sources,
    )
    return [float(score) for score in result["scores"]]


def score_mean(scores: list[float]) -> float:
    """Compute a score mean."""
    if not scores:
        return 0.0
    return float(np.mean(scores))


def score_std(scores: list[float]) -> float:
    """Compute score standard deviation."""
    if not scores:
        return 0.0
    return float(np.std(scores))


def boolean_rate(values: list[bool]) -> float:
    """Compute the proportion of true values."""
    if not values:
        return 0.0
    return float(np.mean(values))


def bootstrap_ci(
    scores: list[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute a deterministic bootstrap confidence interval."""
    if not scores:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    arr = np.array(scores, dtype=float)
    means = [
        float(np.mean(rng.choice(arr, size=len(arr), replace=True)))
        for _ in range(n_boot)
    ]
    return (
        float(np.percentile(means, 100 * alpha / 2)),
        float(np.percentile(means, 100 * (1 - alpha / 2))),
    )
