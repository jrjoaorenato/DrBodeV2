from __future__ import annotations

from pathlib import Path
from typing import Any

from drbode_eval.artifacts import PredictionRecord, read_jsonl, write_json
from drbode_eval.generation.parsing import (
    negation_consistent,
    normalize_text,
    numeric_mismatch,
)
from drbode_eval.metrics.translation import (
    bertscore_f1,
    boolean_rate,
    bootstrap_ci,
    comet_scores,
    corpus_bleu,
    corpus_chrf,
    score_mean,
    score_std,
    sentence_scores,
)

_BERTSCORE_MODEL = "neuralmind/bert-base-portuguese-cased"
_BERTSCORE_LAYER = 9


class TranslationEvaluator:
    """Evaluates translation prediction artifacts."""

    def __init__(self, bootstrap_samples: int = 1000, use_comet: bool = False) -> None:
        """Initialize the evaluator."""
        self.bootstrap_samples = bootstrap_samples
        self.use_comet = use_comet

    def evaluate(self, predictions_path: Path, output_path: Path) -> dict[str, Any]:
        """Evaluate predictions and write metrics JSON."""
        records = list(read_jsonl(predictions_path))
        metrics = self.build_report(records)
        write_json(output_path, metrics)
        return metrics

    def build_report(self, records: list[PredictionRecord]) -> dict[str, Any]:
        """Build a translation report from prediction records."""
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
        sources = [str(record.metadata.get("source_text", "")) for record in valid]

        metric_bleu = evaluate.load("sacrebleu")
        metric_chrf = evaluate.load("chrf")
        metric_bertscore = evaluate.load("bertscore")

        sentence_bleu = sentence_scores(cands, refs, metric_bleu)
        sentence_chrf = sentence_scores(cands, refs, metric_chrf)
        bert_f1 = bertscore_f1(
            cands,
            refs,
            metric_bertscore,
            model_type=_BERTSCORE_MODEL,
            num_layers=_BERTSCORE_LAYER,
        )

        comet_values: list[float] | None = None
        if self.use_comet:
            metric_comet = evaluate.load("comet")
            comet_values = comet_scores(cands, refs, sources, metric_comet)

        return {
            "task_type": "translation",
            "n_predictions": len(records),
            "n_evaluated": len(valid),
            "bleu": corpus_bleu(cands, refs, metric_bleu),
            "bleu_ci": bootstrap_ci(
                sentence_bleu,
                n_boot=self.bootstrap_samples,
            ),
            "chrf": corpus_chrf(cands, refs, metric_chrf),
            "chrf_ci": bootstrap_ci(
                sentence_chrf,
                n_boot=self.bootstrap_samples,
            ),
            "bertscore_f1_mean": score_mean(bert_f1),
            "bertscore_f1_std": score_std(bert_f1),
            "bertscore_f1_ci": bootstrap_ci(
                bert_f1,
                n_boot=self.bootstrap_samples,
            ),
            "comet_mean": score_mean(comet_values) if comet_values else None,
            "negation_accuracy": boolean_rate(
                [
                    negation_consistent(ref, cand)
                    for ref, cand in zip(refs, cands, strict=True)
                ]
            ),
            "numeric_error_rate": boolean_rate(
                [
                    numeric_mismatch(ref, cand)
                    for ref, cand in zip(refs, cands, strict=True)
                ]
            ),
            "errors": sum(record.error is not None for record in records),
        }
