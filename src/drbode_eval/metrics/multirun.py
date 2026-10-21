from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests


def mean(values: list[float]) -> float:
    """Compute mean, returning ``0.0`` for empty input."""
    if not values:
        return 0.0
    return float(np.mean(values))


def sample_std(values: list[float]) -> float:
    """Compute sample standard deviation."""
    if len(values) < 2:
        return 0.0
    return float(np.std(values, ddof=1))


def standard_error(values: list[float]) -> float:
    """Compute standard error of the mean."""
    if len(values) < 2:
        return 0.0
    return float(stats.sem(values))


def mcnemar_pairwise(
    correctness_by_item: dict[str, dict[int, bool]],
    run_indices: list[int],
) -> list[dict[str, Any]]:
    """Compute pairwise McNemar tests across stochastic runs."""
    rows: list[dict[str, Any]] = []
    for left, right in combinations(run_indices, 2):
        paired = [
            values
            for values in correctness_by_item.values()
            if left in values and right in values
        ]
        n00 = sum(not values[left] and not values[right] for values in paired)
        n01 = sum(not values[left] and values[right] for values in paired)
        n10 = sum(values[left] and not values[right] for values in paired)
        n11 = sum(values[left] and values[right] for values in paired)
        result = mcnemar([[n00, n01], [n10, n11]], exact=True)
        rows.append(
            {
                "run_pair": f"{left} vs {right}",
                "n_discordant": int(n01 + n10),
                "left_correct_right_wrong": int(n10),
                "left_wrong_right_correct": int(n01),
                "mcnemar_pvalue_raw": float(result.pvalue),
            }
        )

    if rows:
        raw = [row["mcnemar_pvalue_raw"] for row in rows]
        _, corrected, _, _ = multipletests(raw, alpha=0.05, method="fdr_bh")
        for row, pvalue in zip(rows, corrected, strict=True):
            row["mcnemar_pvalue_fdr"] = float(pvalue)
            row["significant_0.05_fdr"] = bool(pvalue < 0.05)
    return rows


def cohen_kappa_pairwise(
    predictions_by_item: dict[str, dict[int, str]],
    run_indices: list[int],
) -> list[dict[str, Any]]:
    """Compute pairwise Cohen kappa across stochastic runs."""
    rows: list[dict[str, Any]] = []
    for left, right in combinations(run_indices, 2):
        left_values: list[str] = []
        right_values: list[str] = []
        for values in predictions_by_item.values():
            if left in values and right in values:
                left_values.append(values[left])
                right_values.append(values[right])
        rows.append(
            {
                "run_pair": f"{left} vs {right}",
                "cohen_kappa": float(cohen_kappa_score(left_values, right_values)),
            }
        )
    return rows


def fleiss_kappa_binary(
    correctness_by_item: dict[str, dict[int, bool]],
    run_indices: list[int],
) -> float:
    """Compute Fleiss kappa for binary correctness across runs."""
    counts = []
    for values in correctness_by_item.values():
        if all(run in values for run in run_indices):
            correct = sum(bool(values[run]) for run in run_indices)
            counts.append((len(run_indices) - correct, correct))

    if not counts:
        return 0.0

    matrix = np.array(counts, dtype=float)
    n_items, n_raters = matrix.shape[0], len(run_indices)
    p_i = ((matrix**2).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = float(p_i.mean())
    p_j = matrix.sum(axis=0) / (n_items * n_raters)
    p_e = float((p_j**2).sum())
    if p_e == 1.0:
        return 1.0
    return float((p_bar - p_e) / (1.0 - p_e))
