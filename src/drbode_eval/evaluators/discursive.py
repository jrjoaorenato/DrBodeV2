from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from drbode_eval.artifacts import PredictionRecord, read_jsonl, write_json
from drbode_eval.generation.parsing import normalize_text
from drbode_eval.judges.base import Judge, JudgeResult
from drbode_eval.metrics.translation import (
    bootstrap_ci,
    corpus_bleu,
    score_mean,
    score_std,
    sentence_scores,
)

_DEFAULT_BERTSCORE_MODEL = "neuralmind/bert-base-portuguese-cased"
_DEFAULT_BERTSCORE_LAYER = 9


class DiscursiveEvaluator:
    """Evaluates discursive (open-ended) answer artifacts.

    Combines reference-based metrics (BLEU, Portuguese BERTScore F1) with an
    optional LLM-as-judge correctness score. Judge failures are recorded per
    item and never abort the run.
    """

    def __init__(
        self,
        bootstrap_samples: int = 1000,
        bertscore_model: str = _DEFAULT_BERTSCORE_MODEL,
        bertscore_layer: int = _DEFAULT_BERTSCORE_LAYER,
        bertscore_idf: bool = False,
        bertscore_max_length: int = 512,
        judge: Judge | None = None,
        judge_threshold: float = 0.5,
    ) -> None:
        """Initialize the evaluator.

        ``bertscore_max_length`` caps the tokenizer's ``model_max_length`` to
        avoid an ``OverflowError`` on checkpoints that ship without one (see
        :func:`_bertscore_f1`).
        """
        self.bootstrap_samples = bootstrap_samples
        self.bertscore_model = bertscore_model
        self.bertscore_layer = bertscore_layer
        self.bertscore_idf = bertscore_idf
        self.bertscore_max_length = bertscore_max_length
        self.judge = judge
        self.judge_threshold = judge_threshold

    def evaluate(self, predictions_path: Path, output_path: Path) -> dict[str, Any]:
        """Evaluate predictions; write metrics JSON plus judge details."""
        records = list(read_jsonl(predictions_path))
        details_path = output_path.parent / "judge_details.jsonl"
        metrics = self.build_report(records, details_path=details_path)
        write_json(output_path, metrics)
        return metrics

    def build_report(
        self,
        records: list[PredictionRecord],
        details_path: Path | None = None,
    ) -> dict[str, Any]:
        """Build a discursive evaluation report from prediction records."""
        import evaluate

        valid = [
            record
            for record in records
            if record.reference is not None and record.raw_output.strip()
        ]
        refs = [normalize_text(str(record.reference)) for record in valid]
        cands = [
            normalize_text(record.parsed_output or record.raw_output)
            for record in valid
        ]

        metric_bleu = evaluate.load("sacrebleu")
        sentence_bleu = sentence_scores(cands, refs, metric_bleu)

        bert_f1 = _bertscore_f1(
            cands,
            refs,
            model_type=self.bertscore_model,
            num_layers=self.bertscore_layer,
            idf=self.bertscore_idf,
            max_length=self.bertscore_max_length,
        )

        report: dict[str, Any] = {
            "task_type": "discursive",
            "n_predictions": len(records),
            "n_evaluated": len(valid),
            "bleu": corpus_bleu(cands, refs, metric_bleu) if valid else 0.0,
            "bleu_ci": bootstrap_ci(sentence_bleu, n_boot=self.bootstrap_samples),
            "bertscore_f1_mean": score_mean(bert_f1),
            "bertscore_f1_std": score_std(bert_f1),
            "bertscore_f1_ci": bootstrap_ci(bert_f1, n_boot=self.bootstrap_samples),
            "errors": sum(record.error is not None for record in records),
        }

        if self.judge is not None:
            report["judge"] = self._judge_report(valid, details_path)
        return report

    def _judge_report(
        self,
        records: list[PredictionRecord],
        details_path: Path | None,
    ) -> dict[str, Any]:
        assert self.judge is not None
        details: list[dict[str, Any]] = []
        scores: list[float] = []
        n_failed = 0
        for record in records:
            result: JudgeResult = self.judge.score(
                question=str(record.metadata.get("question", record.prompt)),
                reference=str(record.reference or ""),
                answer=record.parsed_output or record.raw_output,
            )
            if result.success:
                scores.append(result.score)
            else:
                n_failed += 1
            details.append(
                {
                    "record_id": record.record_id,
                    "run_index": record.run_index,
                    "score": result.score,
                    "reason": result.reason,
                    "success": result.success,
                }
            )

        if details_path is not None:
            _write_jsonl(details_path, details)

        n_scored = len(scores)
        n_pass = sum(score >= self.judge_threshold for score in scores)
        return {
            "threshold": self.judge_threshold,
            "n_scored": n_scored,
            "n_failed": n_failed,
            "mean_score": score_mean(scores),
            "std_score": score_std(scores),
            "score_ci": bootstrap_ci(scores, n_boot=self.bootstrap_samples),
            "pass_rate": (n_pass / n_scored) if n_scored else 0.0,
        }


def _bertscore_f1(
    predictions: list[str],
    references: list[str],
    model_type: str,
    num_layers: int,
    idf: bool = False,
    max_length: int = 512,
) -> list[float]:
    """Compute Portuguese BERTScore F1, tolerating an empty prediction set.

    Drives ``bert_score.BERTScorer`` directly (instead of the ``evaluate``
    wrapper) so the tokenizer's ``model_max_length`` can be capped before any
    encoding. Some checkpoints (e.g. ``neuralmind/bert-base-portuguese-cased``)
    ship without a usable ``model_max_length``; HuggingFace then defaults it to
    ``VERY_LARGE_INTEGER`` (~1e30), which ``bert_score``'s ``sent_encode``
    forwards as ``max_length`` to the tokenizer, overflowing the C int
    (``OverflowError: int too big to convert``). Capping the value fixes both
    the IDF and non-IDF code paths. See huggingface/evaluate#739.
    """
    if not predictions:
        return []

    from bert_score import BERTScorer

    scorer = BERTScorer(
        model_type=model_type,
        num_layers=num_layers,
        lang="pt",
        rescale_with_baseline=False,
        batch_size=16,
        idf=idf,
    )
    # Cap before any sent_encode call. The scorer builds its tokenizer in
    # __init__ but computes IDF lazily (idf_sents not passed), so this runs first.
    tokenizer = scorer._tokenizer
    if tokenizer.model_max_length is None or tokenizer.model_max_length > max_length:
        tokenizer.model_max_length = max_length
    if idf:
        scorer.compute_idf(references)

    _, _, f1 = scorer.score(predictions, references, batch_size=16)
    return [float(score) for score in f1]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write per-item judge details as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")
