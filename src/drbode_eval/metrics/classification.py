from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from statsmodels.stats.proportion import proportion_confint


def accuracy(y_true: list[str], y_pred: list[str]) -> float:
    """Compute classification accuracy.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.

    Returns:
        Accuracy in ``[0, 1]``.
    """
    if not y_true:
        return 0.0
    return float(accuracy_score(y_true, y_pred))


def count_correct(y_true: list[str], y_pred: list[str]) -> int:
    """Count exact-match predictions."""
    return sum(int(pred == true) for pred, true in zip(y_pred, y_true, strict=True))


def classification_report_dict(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    """Compute a sklearn classification report as a dictionary."""
    if not y_true:
        return {}
    return classification_report(y_true, y_pred, zero_division=0, output_dict=True)


def confusion_matrix_dict(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    """Compute confusion matrix values and corresponding labels."""
    labels = sorted(set(y_true + y_pred))
    if not y_true:
        return {"labels": labels, "matrix": []}
    return {
        "labels": labels,
        "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def wilson_ci(correct: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    """Compute Wilson confidence interval for a binomial proportion."""
    if total == 0:
        return 0.0, 0.0
    low, high = proportion_confint(correct, total, alpha=alpha, method="wilson")
    return float(low), float(high)


def expected_calibration_error(
    probabilities: list[float] | np.ndarray,
    labels: list[int] | np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute expected calibration error.

    Args:
        probabilities: Confidence/probability values in ``[0, 1]``.
        labels: Binary correctness labels.
        n_bins: Number of equal-width bins.

    Returns:
        Expected calibration error.
    """
    probs = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels, dtype=float)
    if probs.size == 0:
        return 0.0

    boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(boundaries[:-1], boundaries[1:], strict=True):
        mask = (probs > low) & (probs <= high)
        proportion = float(mask.mean())
        if proportion > 0.0:
            gap = abs(float(y[mask].mean()) - float(probs[mask].mean()))
            ece += gap * proportion
    return float(ece)


def safe_mean(values: list[int] | list[float]) -> float:
    """Return ``0.0`` for empty lists instead of NaN."""
    if not values:
        return 0.0
    return float(np.mean(values))
