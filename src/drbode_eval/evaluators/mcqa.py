from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from drbode_eval.artifacts import PredictionRecord, read_jsonl, write_json
from drbode_eval.metrics.classification import (
    accuracy,
    classification_report_dict,
    confusion_matrix_dict,
    count_correct,
    expected_calibration_error,
    safe_mean,
    wilson_ci,
)
from drbode_eval.metrics.multirun import (
    cohen_kappa_pairwise,
    fleiss_kappa_binary,
    mcnemar_pairwise,
    mean,
    sample_std,
    standard_error,
)


class MCQAEvaluator:
    """Evaluates MCQA prediction artifacts."""

    def __init__(self, n_bins: int = 10) -> None:
        """Initialize the evaluator."""
        self.n_bins = n_bins

    def evaluate(self, predictions_path: Path, output_path: Path) -> dict[str, Any]:
        """Evaluate predictions and write metrics JSON."""
        records = list(read_jsonl(predictions_path))
        metrics = self.build_report(records)
        write_json(output_path, metrics)
        return metrics

    def build_report(self, records: list[PredictionRecord]) -> dict[str, Any]:
        """Build an MCQA report from prediction records."""
        valid = [record for record in records if record.reference is not None]
        y_true = [str(record.reference) for record in valid]
        y_pred = [str(record.parsed_output or "") for record in valid]
        n_correct = count_correct(y_true, y_pred)
        matrix = confusion_matrix_dict(y_true, y_pred)

        report: dict[str, Any] = {
            "task_type": "mcqa",
            "n_predictions": len(records),
            "n_evaluated": len(valid),
            "accuracy": accuracy(y_true, y_pred),
            "n_correct": n_correct,
            "classification_report": classification_report_dict(y_true, y_pred),
            "confusion_matrix": matrix["matrix"],
            "confusion_matrix_labels": matrix["labels"],
            "per_run": self._per_run_reports(valid),
            "errors": sum(record.error is not None for record in records),
        }

        multirun = self._multirun_report(valid)
        if multirun:
            report["multirun"] = multirun
        return report

    def _per_run_reports(self, records: list[PredictionRecord]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for run_index in sorted({record.run_index for record in records}):
            run_records = [
                record for record in records if record.run_index == run_index
            ]
            y_true = [str(record.reference) for record in run_records]
            y_pred = [str(record.parsed_output or "") for record in run_records]
            correct = [
                int(pred == true)
                for pred, true in zip(y_pred, y_true, strict=True)
            ]
            n_correct = int(sum(correct))
            ci_low, ci_high = wilson_ci(n_correct, len(run_records))
            rows.append(
                {
                    "run_index": run_index,
                    "seed": run_records[0].seed if run_records else None,
                    "n_items": len(run_records),
                    "n_correct": n_correct,
                    "accuracy": safe_mean(correct),
                    "wilson_ci_low": ci_low,
                    "wilson_ci_high": ci_high,
                    "ece": self._ece(run_records),
                }
            )
        return rows

    def _ece(self, records: list[PredictionRecord]) -> float | None:
        usable = [
            record
            for record in records
            if record.confidence is not None and record.reference is not None
        ]
        if not usable:
            return None
        probabilities = [float(record.confidence) for record in usable]
        labels = [int(record.parsed_output == record.reference) for record in usable]
        return expected_calibration_error(probabilities, labels, n_bins=self.n_bins)

    def _multirun_report(self, records: list[PredictionRecord]) -> dict[str, Any]:
        run_indices = sorted({record.run_index for record in records})
        if len(run_indices) < 2:
            return {}

        correctness = _pivot(
            records,
            value_fn=lambda record: record.parsed_output == record.reference,
        )
        predictions = _pivot(
            records,
            value_fn=lambda record: record.parsed_output or "",
        )
        per_run_accuracy = [
            float(
                np.mean(
                    [values[run] for values in correctness.values() if run in values]
                )
            )
            for run in run_indices
        ]
        return {
            "n_runs": len(run_indices),
            "mean_accuracy": mean(per_run_accuracy),
            "std_accuracy": sample_std(per_run_accuracy),
            "sem_accuracy": standard_error(per_run_accuracy),
            "mcnemar_pairwise": mcnemar_pairwise(correctness, run_indices),
            "cohen_kappa_pairwise": cohen_kappa_pairwise(predictions, run_indices),
            "fleiss_kappa_binary": fleiss_kappa_binary(correctness, run_indices),
        }


def _pivot(records: list[PredictionRecord], value_fn: Any) -> dict[str, dict[int, Any]]:
    pivot: dict[str, dict[int, Any]] = {}
    for record in records:
        pivot.setdefault(record.record_id, {})[record.run_index] = value_fn(record)
    return pivot
