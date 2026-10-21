from pathlib import Path

from drbode_eval.artifacts import PredictionRecord, read_jsonl, write_jsonl
from drbode_eval.evaluators.mcqa import MCQAEvaluator
from drbode_eval.metrics.classification import accuracy, count_correct, wilson_ci
from drbode_eval.metrics.multirun import fleiss_kappa_binary, mean, sample_std


def _record(
    record_id: str,
    run_index: int,
    parsed: str,
    reference: str,
) -> PredictionRecord:
    return PredictionRecord(
        prediction_id=f"{record_id}-{run_index}",
        record_id=record_id,
        run_index=run_index,
        seed=42 + run_index,
        task_type="mcqa",
        dataset={"kind": "drbodebench"},
        model={"model_id": "mock"},
        prompt="prompt",
        raw_output=parsed,
        parsed_output=parsed,
        reference=reference,
    )


def test_jsonl_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    records = [_record("a", 0, "A", "A")]

    write_jsonl(path, records)

    assert list(read_jsonl(path)) == records


def test_classification_metrics_are_pure_functions() -> None:
    y_true = ["A", "B"]
    y_pred = ["A", "C"]

    assert accuracy(y_true, y_pred) == 0.5
    assert count_correct(y_true, y_pred) == 1
    assert wilson_ci(correct=1, total=2)[0] >= 0.0


def test_multirun_metrics_are_pure_functions() -> None:
    correctness = {"a": {0: True, 1: True}, "b": {0: False, 1: True}}

    assert mean([0.5, 1.0]) == 0.75
    assert sample_std([0.5, 1.0]) > 0.0
    assert fleiss_kappa_binary(correctness, [0, 1]) <= 1.0


def test_mcqa_evaluator_assembles_report_from_records() -> None:
    records = [
        _record("a", 0, "A", "A"),
        _record("b", 0, "C", "B"),
    ]

    report = MCQAEvaluator().build_report(records)

    assert report["n_evaluated"] == 2
    assert report["accuracy"] == 0.5
    assert report["n_correct"] == 1
