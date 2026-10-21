from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Annotated

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import typer

from drbode_core.config import setup_logging
from drbode_eval.benchmark import BenchmarkRunError, BenchmarkRunner
from drbode_eval.config import (
    JudgeConfig,
    load_eval_benchmark_config,
    load_eval_config,
    load_eval_matrix_config,
)
from drbode_eval.evaluators.discursive import DiscursiveEvaluator
from drbode_eval.evaluators.mcqa import MCQAEvaluator
from drbode_eval.evaluators.translation import TranslationEvaluator
from drbode_eval.generation.runner import InferenceRunner
from drbode_eval.judges import build_judge
from drbode_eval.matrix import EvaluationMatrixRunner, MatrixRunError
from drbode_eval.pipeline import run_evaluation

setup_logging()
logger = logging.getLogger(__name__)
app = typer.Typer(help="Run reproducible evaluation pipelines.")


@app.command()
def generate(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Evaluation YAML file."),
    ],
) -> None:
    """Run generation and write raw prediction artifacts."""
    run_config = load_eval_config(config)
    predictions_path = InferenceRunner(run_config).run()
    logger.info("Predictions written to %s", predictions_path)


@app.command()
def evaluate(
    predictions: Annotated[
        Path,
        typer.Option("--predictions", "-p", help="Path to predictions.jsonl."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Path to metrics.json."),
    ],
    task_type: Annotated[
        str,
        typer.Option("--task-type", help="mcqa, translation, or discursive."),
    ] = "mcqa",
    n_bins: Annotated[
        int,
        typer.Option("--n-bins", help="Calibration bin count."),
    ] = 10,
    bootstrap_samples: Annotated[
        int,
        typer.Option(
            "--bootstrap-samples",
            help="Translation/discursive bootstrap sample count.",
        ),
    ] = 1000,
    use_comet: Annotated[
        bool,
        typer.Option("--comet", help="Enable COMET metric."),
    ] = False,
    judge_provider: Annotated[
        str,
        typer.Option("--judge-provider", help="Discursive judge: openai/gemini/local."),
    ] = "openai",
    judge_model: Annotated[
        str | None,
        typer.Option(
            "--judge-model",
            help="Discursive judge model id. Omit to skip the LLM judge.",
        ),
    ] = None,
    judge_threshold: Annotated[
        float,
        typer.Option("--judge-threshold", help="Discursive judge pass threshold."),
    ] = 0.5,
    bertscore_max_length: Annotated[
        int,
        typer.Option(
            "--bertscore-max-length",
            help="Cap on the BERTScore tokenizer max length (discursive).",
        ),
    ] = 512,
) -> None:
    """Evaluate existing prediction artifacts."""
    if task_type == "mcqa":
        MCQAEvaluator(n_bins=n_bins).evaluate(predictions, output)
    elif task_type == "translation":
        TranslationEvaluator(
            bootstrap_samples=bootstrap_samples,
            use_comet=use_comet,
        ).evaluate(predictions, output)
    elif task_type == "discursive":
        judge = None
        if judge_model:
            judge = build_judge(
                JudgeConfig(
                    provider=judge_provider,
                    model=judge_model,
                    threshold=judge_threshold,
                )
            )
        DiscursiveEvaluator(
            bootstrap_samples=bootstrap_samples,
            bertscore_max_length=bertscore_max_length,
            judge=judge,
            judge_threshold=judge_threshold,
        ).evaluate(predictions, output)
    else:
        raise typer.BadParameter(
            "task_type must be 'mcqa', 'translation', or 'discursive'."
        )
    logger.info("Metrics written to %s", output)


@app.command("export-translations")
def export_translations(
    predictions: Annotated[
        Path,
        typer.Option("--predictions", "-p", help="Path to predictions.jsonl."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Path to the output CSV."),
    ],
) -> None:
    """Export report translations to CSV keyed by study_uid and field."""
    import csv

    from drbode_eval.artifacts import read_jsonl

    output.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["study_uid", "field", "split", "source_text", "translation"])
        for record in read_jsonl(predictions):
            meta = record.metadata
            writer.writerow(
                [
                    meta.get("study_uid", record.record_id),
                    meta.get("field", ""),
                    meta.get("split", ""),
                    meta.get("source_text", ""),
                    record.parsed_output or record.raw_output,
                ]
            )
            n += 1
    logger.info("Wrote %d translation rows to %s", n, output)


@app.command()
def run(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Evaluation YAML file."),
    ],
) -> None:
    """Run generation and evaluation from one config."""
    run_config = load_eval_config(config)
    metrics_path = run_evaluation(run_config)
    logger.info("Evaluation complete. Metrics written to %s", metrics_path)


@app.command("run-matrix")
def run_matrix(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Evaluation matrix YAML file."),
    ],
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Show planned runs without loading models."),
    ] = False,
) -> None:
    """Run every model-dataset combination from a matrix config."""
    matrix_config = load_eval_matrix_config(config)
    matrix_runner = EvaluationMatrixRunner(matrix_config)
    if dry_run:
        for run_config in matrix_runner.iter_run_configs():
            logger.info(
                "Planned dataset=%s model=%s output=%s",
                run_config.dataset.path,
                run_config.model.model_id,
                run_config.output_dir,
            )
        return
    try:
        metrics_paths = matrix_runner.run()
    except MatrixRunError as exc:
        for failure in exc.failures:
            logger.error(
                "Failed dataset=%s model=%s: %s",
                failure.dataset_path,
                failure.model_id,
                failure.error,
            )
        raise typer.Exit(code=1) from exc
    logger.info("Evaluation matrix complete: %d run(s).", len(metrics_paths))


@app.command("run-benchmark")
def run_benchmark(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Benchmark suite YAML file."),
    ],
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model id to evaluate across the suite."),
    ],
    wrapper: Annotated[
        str | None,
        typer.Option("--wrapper", help="Override model wrapper for every dataset."),
    ] = None,
    inventory: Annotated[
        Path | None,
        typer.Option("--inventory", help="Override the models.yaml inventory path."),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option("--device", help="Override the inference device."),
    ] = None,
    thinking_mode: Annotated[
        bool | None,
        typer.Option(
            "--thinking-mode/--no-thinking-mode",
            help="Override thinking mode for every dataset.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Show planned runs without loading models."),
    ] = False,
) -> None:
    """Run greedy-decode generation and evaluation for one model across the
    full benchmark dataset suite (drbodebench, healthqa_br, medqa, mmlu,
    pubmedqa, translations)."""
    benchmark_config = load_eval_benchmark_config(config)
    runner = BenchmarkRunner(
        benchmark_config,
        model_id=model,
        wrapper=wrapper,
        inventory_path=inventory,
        device=device,
        thinking_mode=thinking_mode,
    )
    if dry_run:
        for run_config in runner.iter_run_configs():
            logger.info(
                "Planned dataset=%s model=%s output=%s",
                run_config.dataset.kind,
                run_config.model.model_id,
                run_config.output_dir,
            )
        return
    try:
        metrics_paths = runner.run()
    except BenchmarkRunError as exc:
        for failure in exc.failures:
            logger.error(
                "Failed dataset=%s (%s): %s",
                failure.dataset_slug,
                failure.dataset_config,
                failure.error,
            )
        raise typer.Exit(code=1) from exc
    logger.info(
        "Benchmark complete for %s: %d/%d dataset(s) evaluated.",
        model,
        len(metrics_paths),
        len(benchmark_config.datasets),
    )


if __name__ == "__main__":
    app()
