from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from drbode_eval.config import (
    EvalMatrixConfig,
    EvalRunConfig,
    dataset_slug,
    dump_config,
    load_eval_config,
)
from drbode_eval.naming import resource_slug
from drbode_eval.pipeline import run_evaluation

logger = logging.getLogger(__name__)

EvaluationFunction = Callable[[EvalRunConfig], Path]


@dataclass(frozen=True)
class MatrixRunFailure:
    """Describe one failed model and dataset combination."""

    model_id: str
    dataset_path: str
    error: Exception


class MatrixRunError(RuntimeError):
    """Raised after one or more evaluation matrix runs fail."""

    def __init__(self, failures: list[MatrixRunFailure]) -> None:
        """Initialize the aggregated error.

        Args:
            failures: Failed matrix combinations.
        """
        self.failures = tuple(failures)
        super().__init__(f"{len(failures)} evaluation matrix run(s) failed.")


class EvaluationMatrixRunner:
    """Build and sequentially execute model-dataset evaluation combinations."""

    def __init__(
        self,
        config: EvalMatrixConfig,
        evaluation_function: EvaluationFunction = run_evaluation,
    ) -> None:
        """Initialize the matrix runner.

        Args:
            config: Validated matrix configuration.
            evaluation_function: Function used to execute one resolved run.
        """
        self.config = config
        self._evaluation_function = evaluation_function

    def iter_run_configs(self) -> Iterator[EvalRunConfig]:
        """Yield a validated run config for every model-dataset combination."""
        base_config = load_eval_config(self.config.base_config)
        output_dirs: set[Path] = set()
        dataset_paths: list[str | None] = self.config.datasets or [None]

        for dataset_path in dataset_paths:
            current_dataset_slug = (
                resource_slug(dataset_path)
                if dataset_path is not None
                else dataset_slug(base_config.dataset)
            )
            for model_id in self.config.models:
                model_slug = resource_slug(model_id)
                output_dir = (
                    self.config.output_dir / current_dataset_slug / model_slug
                )
                if output_dir in output_dirs:
                    raise ValueError(
                        f"Matrix values produce duplicate output path: {output_dir}"
                    )
                output_dirs.add(output_dir)
                yield _build_run_config(
                    base_config=base_config,
                    dataset_path=dataset_path,
                    model_id=model_id,
                    output_dir=output_dir,
                )

    def run(self) -> list[Path]:
        """Execute the matrix and return metrics paths for successful runs.

        Raises:
            MatrixRunError: If one or more combinations fail.
        """
        metrics_paths: list[Path] = []
        failures: list[MatrixRunFailure] = []
        total = len(self.config.models) * max(1, len(self.config.datasets))

        for index, run_config in enumerate(self.iter_run_configs(), start=1):
            logger.info(
                "Starting matrix run %d/%d: dataset=%s model=%s",
                index,
                total,
                run_config.dataset.path,
                run_config.model.model_id,
            )
            try:
                metrics_paths.append(self._evaluation_function(run_config))
            except Exception as exc:
                logger.exception("Matrix run failed: %s", run_config.name)
                failures.append(
                    MatrixRunFailure(
                        model_id=run_config.model.model_id,
                        dataset_path=run_config.dataset.path or run_config.dataset.kind,
                        error=exc,
                    )
                )
                if not self.config.continue_on_error:
                    break

        if failures:
            raise MatrixRunError(failures)
        return metrics_paths


def _build_run_config(
    base_config: EvalRunConfig,
    dataset_path: str | None,
    model_id: str,
    output_dir: Path,
) -> EvalRunConfig:
    """Apply matrix values to a copy of the base evaluation config."""
    raw_config = dump_config(base_config)
    current_dataset_slug = (
        resource_slug(dataset_path)
        if dataset_path is not None
        else dataset_slug(base_config.dataset)
    )
    raw_config["name"] = f"{current_dataset_slug}__{resource_slug(model_id)}"
    raw_config["output_dir"] = str(output_dir)
    if dataset_path is not None:
        raw_config["dataset"]["kind"] = "medqa"
        raw_config["dataset"]["name"] = None
        raw_config["dataset"]["path"] = dataset_path
    raw_config["model"]["model_id"] = model_id
    return EvalRunConfig.model_validate(raw_config)
