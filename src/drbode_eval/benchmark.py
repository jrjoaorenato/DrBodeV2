from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from drbode_eval.artifacts import read_jsonl, write_json
from drbode_eval.config import (
    EvalBenchmarkConfig,
    EvalRunConfig,
    dataset_slug,
    dump_config,
    load_eval_config,
)
from drbode_eval.model_inventory import model_base_id, read_model_inventory
from drbode_eval.naming import resource_slug
from drbode_eval.pipeline import run_evaluation
from drbode_eval.significance import (
    CANONICAL_BOOTSTRAP_SAMPLES,
    CANONICAL_PERMUTATION_SAMPLES,
    DEFAULT_SEED,
    apply_holm_correction,
    compare_greedy_predictions,
)

logger = logging.getLogger(__name__)

EvaluationFunction = Callable[[EvalRunConfig], Path]


@dataclass(frozen=True)
class BenchmarkRunFailure:
    """Describe one failed dataset within a benchmark run."""

    dataset_slug: str
    dataset_config: str
    error: Exception


class BenchmarkRunError(RuntimeError):
    """Raised after one or more benchmark dataset runs fail."""

    def __init__(self, failures: list[BenchmarkRunFailure]) -> None:
        """Initialize the aggregated error.

        Args:
            failures: Failed benchmark datasets.
        """
        self.failures = tuple(failures)
        super().__init__(f"{len(failures)} benchmark dataset run(s) failed.")


class BenchmarkRunner:
    """Run every dataset in a benchmark suite for one model."""

    def __init__(
        self,
        config: EvalBenchmarkConfig,
        model_id: str,
        wrapper: str | None = None,
        inventory_path: Path | None = None,
        device: str | None = None,
        thinking_mode: bool | None = None,
        evaluation_function: EvaluationFunction = run_evaluation,
    ) -> None:
        """Initialize the benchmark runner.

        Args:
            config: Validated benchmark suite configuration.
            model_id: Model identifier to evaluate across every dataset.
            wrapper: Optional model wrapper override applied to every dataset.
            inventory_path: Optional model inventory path override.
            device: Optional device override.
            thinking_mode: Optional thinking-mode override.
            evaluation_function: Function used to execute one resolved run.
        """
        self.config = config
        self.model_id = model_id
        self.wrapper = wrapper
        self.inventory_path = inventory_path
        self.device = device
        self.thinking_mode = thinking_mode
        self._evaluation_function = evaluation_function

    def iter_run_configs(self) -> Iterator[EvalRunConfig]:
        """Yield a validated run config for every benchmark dataset."""
        model_slug = resource_slug(self.model_id)
        output_dirs: set[Path] = set()

        for dataset_config_path in self.config.datasets:
            base_config = load_eval_config(dataset_config_path)
            raw_config = dump_config(base_config)
            raw_config["model"]["model_id"] = self.model_id
            if self.wrapper is not None:
                raw_config["model"]["wrapper"] = self.wrapper
            if self.inventory_path is not None:
                raw_config["model"]["inventory_path"] = str(self.inventory_path)
            if self.device is not None:
                raw_config["model"]["device"] = self.device
            if self.thinking_mode is not None:
                raw_config["model"]["thinking_mode"] = self.thinking_mode

            slug = dataset_slug(base_config.dataset)
            output_dir = self.config.output_dir / model_slug / slug
            if output_dir in output_dirs:
                raise ValueError(
                    f"Benchmark datasets produce duplicate output path: {output_dir}"
                )
            output_dirs.add(output_dir)

            raw_config["name"] = f"{slug}__{model_slug}__greedy"
            raw_config["output_dir"] = str(output_dir)
            yield EvalRunConfig.model_validate(raw_config)

    def run(self) -> list[Path]:
        """Execute the benchmark suite and return metrics paths for successful runs.

        After all datasets have run, if this model has a ``base-model`` entry
        in its inventory and that base model was already benchmarked into the
        same ``output_dir``, a paired significance test (fine-tuned vs base)
        is computed per shared MCQA dataset and written to
        ``<output_dir>/<model_slug>/significance_vs_base.json``. This step
        never fails the benchmark run itself.

        Raises:
            BenchmarkRunError: If one or more datasets fail.
        """
        metrics_paths: list[Path] = []
        successful_configs: list[EvalRunConfig] = []
        failures: list[BenchmarkRunFailure] = []
        total = len(self.config.datasets)

        for index, (dataset_config_path, run_config) in enumerate(
            zip(self.config.datasets, self.iter_run_configs(), strict=True),
            start=1,
        ):
            slug = dataset_slug(run_config.dataset)
            logger.info(
                "Starting benchmark run %d/%d: dataset=%s model=%s",
                index,
                total,
                slug,
                run_config.model.model_id,
            )
            try:
                metrics_paths.append(self._evaluation_function(run_config))
                successful_configs.append(run_config)
            except Exception as exc:
                logger.exception("Benchmark dataset run failed: %s", run_config.name)
                failures.append(
                    BenchmarkRunFailure(
                        dataset_slug=slug,
                        dataset_config=str(dataset_config_path),
                        error=exc,
                    )
                )
                if not self.config.continue_on_error:
                    break

        try:
            self._write_significance_vs_base(successful_configs)
        except Exception:
            logger.exception(
                "Significance comparison vs base model failed; continuing."
            )

        if failures:
            raise BenchmarkRunError(failures)
        return metrics_paths

    def _write_significance_vs_base(
        self, successful_configs: list[EvalRunConfig]
    ) -> None:
        """Compare this model against its base model on every shared MCQA dataset."""
        if not successful_configs:
            return
        inventory = read_model_inventory(successful_configs[0].model.inventory_path)
        base_id = model_base_id(self.model_id, inventory)
        if not base_id or base_id == self.model_id:
            return

        model_slug = resource_slug(self.model_id)
        base_slug = resource_slug(base_id)
        comparisons: list[dict[str, Any]] = []

        for run_config in successful_configs:
            if run_config.evaluation.task_type != "mcqa":
                continue
            slug = dataset_slug(run_config.dataset)
            base_predictions_path = (
                self.config.output_dir / base_slug / slug / "predictions.jsonl"
            )
            model_predictions_path = run_config.output_dir / "predictions.jsonl"
            if not base_predictions_path.is_file():
                continue
            if not model_predictions_path.is_file():
                continue
            try:
                comparison = compare_greedy_predictions(
                    list(read_jsonl(base_predictions_path)),
                    list(read_jsonl(model_predictions_path)),
                    dataset=slug,
                    model_a=base_id,
                    model_b=self.model_id,
                )
            except ValueError:
                logger.warning(
                    "Skipping significance test for dataset=%s (%s vs %s): "
                    "no shared items",
                    slug,
                    base_id,
                    self.model_id,
                )
                continue
            comparisons.append(comparison)

        if not comparisons:
            return

        apply_holm_correction(comparisons)
        report = {
            "model": self.model_id,
            "base_model": base_id,
            "bootstrap_samples": CANONICAL_BOOTSTRAP_SAMPLES,
            "permutation_samples": CANONICAL_PERMUTATION_SAMPLES,
            "seed": DEFAULT_SEED,
            "primary_test": "McNemar exact conditional binomial test",
            "secondary_test": "paired sign-flip randomization test",
            "multiplicity": "Holm correction across this benchmark's MCQA datasets",
            "comparisons": comparisons,
        }
        output_path = self.config.output_dir / model_slug / "significance_vs_base.json"
        write_json(output_path, report)
        logger.info(
            "Wrote significance report vs base %s to %s (%d dataset(s))",
            base_id,
            output_path,
            len(comparisons),
        )
