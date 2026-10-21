from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from scipy import stats

from drbode_eval.artifacts import PredictionRecord

# Numerical defaults implemented by this analysis. The base seed is an
# implementation convention for reproducibility, not a pre-specified method.
CANONICAL_BOOTSTRAP_SAMPLES = 5_000
CANONICAL_PERMUTATION_SAMPLES = 5_000
DEFAULT_SEED = 20_260_818


def item_correctness(records: list[PredictionRecord]) -> dict[str, float]:
    """Collapse repeated decoding runs to each item's mean correctness."""
    totals: dict[str, list[float]] = {}
    for record in records:
        if record.reference is None:
            continue
        correct = float(record.parsed_output == record.reference)
        totals.setdefault(record.record_id, []).append(correct)
    return {record_id: float(np.mean(values)) for record_id, values in totals.items()}


def majority_correctness(records: list[PredictionRecord]) -> dict[str, int]:
    """Return binary correctness under majority vote across decoding runs.

    Requires every item to share the same odd number of runs (a single
    greedy decode, the common case here, trivially satisfies this).
    """
    run_counts: dict[str, set[int]] = {}
    for record in records:
        if record.reference is None:
            continue
        run_counts.setdefault(record.record_id, set()).add(record.run_index)
    n_runs = {len(runs) for runs in run_counts.values()}
    if len(n_runs) > 1:
        raise ValueError("All items must share the same number of decoding runs")
    if n_runs and next(iter(n_runs)) % 2 == 0:
        raise ValueError("Majority-vote McNemar requires an odd number of runs")
    return {
        record_id: int(value > 0.5)
        for record_id, value in item_correctness(records).items()
    }


def paired_bootstrap(
    left: np.ndarray,
    right: np.ndarray,
    samples: int,
    seed: int,
) -> dict[str, float]:
    """Paired percentile bootstrap over items for accuracies and difference."""
    rng = np.random.Generator(np.random.PCG64(seed))
    n_items = len(left)
    left_means: list[np.ndarray] = []
    right_means: list[np.ndarray] = []
    batch_size = min(1_000, samples)
    for start in range(0, samples, batch_size):
        size = min(batch_size, samples - start)
        indices = rng.integers(0, n_items, size=(size, n_items))
        left_means.append(left[indices].mean(axis=1))
        right_means.append(right[indices].mean(axis=1))
    left_boot = np.concatenate(left_means)
    right_boot = np.concatenate(right_means)
    difference = right_boot - left_boot
    return {
        "accuracy_a_ci_low": float(np.quantile(left_boot, 0.025)),
        "accuracy_a_ci_high": float(np.quantile(left_boot, 0.975)),
        "accuracy_b_ci_low": float(np.quantile(right_boot, 0.025)),
        "accuracy_b_ci_high": float(np.quantile(right_boot, 0.975)),
        "difference_ci_low": float(np.quantile(difference, 0.025)),
        "difference_ci_high": float(np.quantile(difference, 0.975)),
        "difference_ci_lower_one_sided_95": float(np.quantile(difference, 0.05)),
    }


def paired_randomization_pvalue(
    differences: np.ndarray,
    samples: int,
    seed: int,
) -> float:
    """Two-sided paired sign-flip randomization test for a mean difference."""
    nonzero = differences[differences != 0]
    if len(nonzero) == 0:
        return 1.0
    rng = np.random.Generator(np.random.PCG64(seed))
    observed = abs(float(nonzero.mean()))
    extreme = 0
    batch_size = min(2_000, samples)
    for start in range(0, samples, batch_size):
        size = min(batch_size, samples - start)
        signs = rng.choice((-1.0, 1.0), size=(size, len(nonzero)))
        permuted = (signs * nonzero).mean(axis=1)
        extreme += int((np.abs(permuted) >= observed).sum())
    return float((extreme + 1) / (samples + 1))


def exact_mcnemar(
    left: dict[str, int], right: dict[str, int]
) -> dict[str, float | int]:
    """Exact McNemar test and matched-pairs odds ratio on binary outcomes."""
    common_ids = sorted(set(left) & set(right))
    a = np.array([left[record_id] for record_id in common_ids], dtype=int)
    b = np.array([right[record_id] for record_id in common_ids], dtype=int)
    b_better = int(((a == 0) & (b == 1)).sum())
    b_worse = int(((a == 1) & (b == 0)).sum())
    discordant = b_better + b_worse
    if discordant == 0:
        return {
            "b_better_items": 0,
            "b_worse_items": 0,
            "discordant_items": 0,
            "mcnemar_p_raw": 1.0,
            "matched_odds_ratio": 1.0,
            "matched_odds_ratio_ci_low": 0.0,
            "matched_odds_ratio_ci_high": float("inf"),
        }

    binomial = stats.binomtest(b_better, discordant, p=0.5)
    probability_ci = binomial.proportion_ci(confidence_level=0.95, method="exact")
    odds = (b_better + 0.5) / (b_worse + 0.5)
    odds_low = _probability_to_odds(float(probability_ci.low))
    odds_high = _probability_to_odds(float(probability_ci.high))
    return {
        "b_better_items": b_better,
        "b_worse_items": b_worse,
        "discordant_items": discordant,
        "mcnemar_p_raw": float(binomial.pvalue),
        "matched_odds_ratio": float(odds),
        "matched_odds_ratio_ci_low": odds_low,
        "matched_odds_ratio_ci_high": odds_high,
    }


def holm_adjust(pvalues: list[float]) -> list[float]:
    """Holm step-down family-wise error correction, preserving input order."""
    n = len(pvalues)
    order = sorted(range(n), key=lambda index: pvalues[index])
    adjusted = [0.0] * n
    running_max = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (n - rank) * pvalues[index])
        running_max = max(running_max, value)
        adjusted[index] = running_max
    return adjusted


def compare_greedy_predictions(
    predictions_a: list[PredictionRecord],
    predictions_b: list[PredictionRecord],
    *,
    dataset: str,
    model_a: str,
    model_b: str,
    bootstrap_samples: int = CANONICAL_BOOTSTRAP_SAMPLES,
    permutation_samples: int = CANONICAL_PERMUTATION_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Paired comparison between two models' predictions on shared items.

    Effects are reported as ``model_b`` minus ``model_a`` (e.g. fine-tuned
    minus base).
    """
    items_a = item_correctness(predictions_a)
    items_b = item_correctness(predictions_b)
    common_ids = sorted(set(items_a) & set(items_b))
    if not common_ids:
        raise ValueError(
            f"No shared item ids between {model_a} and {model_b} on {dataset}"
        )

    left = np.array([items_a[record_id] for record_id in common_ids])
    right = np.array([items_b[record_id] for record_id in common_ids])
    differences = right - left

    comparison_seed = _stable_seed(seed, dataset, model_a, model_b)
    bootstrap_seed = comparison_seed
    randomization_seed = comparison_seed + 1

    common = set(common_ids)
    bootstrap = paired_bootstrap(left, right, bootstrap_samples, bootstrap_seed)
    mcnemar = exact_mcnemar(
        majority_correctness([r for r in predictions_a if r.record_id in common]),
        majority_correctness([r for r in predictions_b if r.record_id in common]),
    )
    std = float(differences.std(ddof=1)) if len(differences) > 1 else 0.0

    return {
        "dataset": dataset,
        "model_a": model_a,
        "model_b": model_b,
        "n_items": len(common_ids),
        "n_items_a_only": len(set(items_a) - set(items_b)),
        "n_items_b_only": len(set(items_b) - set(items_a)),
        "accuracy_a": float(left.mean()),
        "accuracy_b": float(right.mean()),
        "difference": float(differences.mean()),
        "difference_pp": float(100 * differences.mean()),
        "paired_standardized_effect": (
            float(differences.mean() / std) if std else 0.0
        ),
        "bootstrap_seed": bootstrap_seed,
        "randomization_seed": randomization_seed,
        "randomization_p_raw": paired_randomization_pvalue(
            differences, permutation_samples, randomization_seed
        ),
        **bootstrap,
        **mcnemar,
    }


def apply_holm_correction(comparisons: list[dict[str, Any]]) -> None:
    """Add Holm-adjusted p-values in place, across the given family of tests."""
    for raw_key, holm_key in (
        ("mcnemar_p_raw", "mcnemar_p_holm"),
        ("randomization_p_raw", "randomization_p_holm"),
    ):
        pvalues = [comparison[raw_key] for comparison in comparisons]
        adjusted = holm_adjust(pvalues)
        for comparison, value in zip(comparisons, adjusted, strict=True):
            comparison[holm_key] = value
    for comparison in comparisons:
        comparison["significant_holm_0_05"] = bool(
            comparison["mcnemar_p_holm"] < 0.05
        )


def _probability_to_odds(probability: float) -> float:
    if probability <= 0:
        return 0.0
    if probability >= 1:
        return float("inf")
    return probability / (1 - probability)


def _stable_seed(seed: int, *parts: str) -> int:
    digest = hashlib.sha256(":".join((str(seed), *parts)).encode()).hexdigest()
    return int(digest[:8], 16)
