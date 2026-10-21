from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from drbode_eval.model_inventory import model_display_name
from drbode_eval.naming import resource_slug

_ARTIFACT_FILENAMES = ("metrics.json", "predictions.jsonl", "config.resolved.json")

LEADERBOARD_SPEC: list[tuple[str, str, str]] = [
    ("drbodebench", "DrBodeBench", "accuracy"),
    ("healthqa_br", "HealthQA-BR", "accuracy"),
    ("medqa", "MedQA", "accuracy"),
    ("mmlu", "MMLU", "accuracy_group"),
    ("pubmedqa", "PubMedQA", "accuracy"),
    ("headqa_en", "HeadQA (EN)", "accuracy"),
    ("headqa_es", "HeadQA (ES)", "accuracy"),
    ("frenchmedmcqa", "FrenchMedMCQA", "accuracy"),
    ("perumedqa", "PeruMedQA", "accuracy"),
    ("medexpqa_en", "MedExpQA (EN)", "accuracy"),
    ("medexpqa_es", "MedExpQA (ES)", "accuracy"),
    ("medexpqa_fr", "MedExpQA (FR)", "accuracy"),
    ("medexpqa_it", "MedExpQA (IT)", "accuracy"),
    ("medqa_swe", "Swedish MedQA", "accuracy"),
    ("translation_flores", "Translation (FLORES+)", "bleu"),
    ("translation_opus", "Translation (OPUS-100)", "bleu"),
    ("translation_wmt24biomed", "Translation (WMT24 Biomed)", "bleu"),
]

_METRIC_UNIT_SUFFIX = {
    "accuracy": "acc",
    "bleu": "BLEU",
}

_DATASET_LABELS: dict[str, str] = {
    "drbodebench": "DrBodeBench",
    "healthqa_br": "HealthQA-BR",
    "medqa": "MedQA",
    "pubmedqa": "PubMedQA",
    "headqa_en": "HeadQA (EN)",
    "headqa_es": "HeadQA (ES)",
    "frenchmedmcqa": "FrenchMedMCQA",
    "perumedqa": "PeruMedQA",
    "medexpqa_en": "MedExpQA (EN)",
    "medexpqa_es": "MedExpQA (ES)",
    "medexpqa_fr": "MedExpQA (FR)",
    "medexpqa_it": "MedExpQA (IT)",
    "medqa_swe": "Swedish MedQA",
    "translation_flores": "Translation (FLORES+)",
    "translation_opus": "Translation (OPUS-100)",
    "translation_wmt24biomed": "Translation (WMT24 Biomed)",
    "discursive": "Discursive",
    "mrrate": "MRRate",
}


@dataclass(frozen=True)
class EvaluationRun:
    """One discovered evaluation run and its optional artifacts."""

    directory: Path
    root: Path
    metrics: dict[str, Any]
    config: dict[str, Any]

    @property
    def relative_path(self) -> str:
        try:
            return str(self.directory.relative_to(self.root))
        except ValueError:
            return str(self.directory)

    @property
    def name(self) -> str:
        return str(self.config.get("name") or self.relative_path)

    @property
    def task_type(self) -> str:
        return str(
            self.metrics.get("task_type")
            or self.config.get("evaluation", {}).get("task_type")
            or "unknown"
        )

    @property
    def model_id(self) -> str:
        return str(self.config.get("model", {}).get("model_id") or "unknown")

    @property
    def dataset_name(self) -> str:
        dataset = self.config.get("dataset", {})
        return str(
            dataset.get("name")
            or dataset.get("path")
            or dataset.get("translation_name")
            or dataset.get("kind")
            or "unknown"
        )

    @property
    def has_predictions(self) -> bool:
        return (self.directory / "predictions.jsonl").is_file()

    @property
    def is_evaluated(self) -> bool:
        return bool(self.metrics)

    @property
    def dataset_slug(self) -> str:
        """Fine-grained dataset identity (MMLU subsets stay distinct)."""
        dataset = self.config.get("dataset", {})
        kind = str(dataset.get("kind") or "unknown")
        if kind == "translation":
            # ``name`` holds the translation variant (flores/opus/wmt24biomed);
            # ``translation_name`` is a fallback for pre-refactor artifacts
            # that predate folding it into ``name``.
            variant = dataset.get("name") or dataset.get("translation_name") or "unknown"
            return f"translation_{variant}"
        if kind == "medqa":
            identifier = str(dataset.get("name") or dataset.get("path") or "").lower()
            if "mmlu" in identifier:
                return resource_slug(str(dataset.get("name") or dataset.get("path")))
            return "medqa"
        if kind in ("headqa", "medexpqa"):
            language = dataset.get("language") or "unknown"
            return f"{kind}_{language}"
        return kind

    @property
    def leaderboard_group(self) -> str | None:
        """Coarse leaderboard column this run belongs to, if any."""
        slug = self.dataset_slug
        if slug.startswith("mmlu"):
            return "mmlu"
        if slug in {
            "drbodebench",
            "healthqa_br",
            "medqa",
            "pubmedqa",
            "headqa_en",
            "headqa_es",
            "frenchmedmcqa",
            "perumedqa",
            "medexpqa_en",
            "medexpqa_es",
            "medexpqa_fr",
            "medexpqa_it",
            "medqa_swe",
            "translation_flores",
            "translation_opus",
            "translation_wmt24biomed",
        }:
            return slug
        return None

    @property
    def is_greedy(self) -> bool:
        generation = self.config.get("generation", {})
        dataset = self.config.get("dataset", {})
        return (
            generation.get("do_sample") is False
            and not dataset.get("shuffle_options", False)
            and dataset.get("shuffle_seed") is None
        )

    @property
    def decode_label(self) -> str:
        if self.is_greedy:
            return "Greedy"
        generation = self.config.get("generation", {})
        dataset = self.config.get("dataset", {})
        parts: list[str] = []
        if generation.get("do_sample"):
            parts.append(
                "Sampling ("
                f"T={generation.get('temperature')}, "
                f"top_p={generation.get('top_p')}, "
                f"runs={generation.get('num_runs')})"
            )
        if dataset.get("shuffle_options"):
            parts.append("shuffled options")
        if dataset.get("shuffle_seed") is not None:
            parts.append(f"shuffled dataset (seed={dataset.get('shuffle_seed')})")
        return "; ".join(parts) if parts else "Non-greedy"


def discover_runs(root: Path) -> list[EvaluationRun]:
    """Recursively find evaluation artifact directories below ``root``.

    A run is identified by any canonical evaluator artifact.  Missing metrics
    are retained so generation-only or interrupted jobs remain visible.
    Invalid JSON is treated as an absent optional artifact; the UI can still
    expose the rest of the run instead of failing the entire dashboard.
    """
    root = root.expanduser().resolve()
    if not root.is_dir():
        return []

    directories: set[Path] = set()
    for filename in _ARTIFACT_FILENAMES:
        directories.update(path.parent for path in root.rglob(filename))

    runs = [
        EvaluationRun(
            directory=directory,
            root=root,
            metrics=_read_json_object(directory / "metrics.json"),
            config=_read_json_object(directory / "config.resolved.json"),
        )
        for directory in directories
    ]
    return sorted(runs, key=lambda run: (run.name.lower(), run.relative_path.lower()))


def overview_dataframe(runs: list[EvaluationRun]) -> pd.DataFrame:
    """Return comparable, task-aware summary columns for discovered runs."""
    rows: list[dict[str, Any]] = []
    for run in runs:
        metrics = run.metrics
        judge_value = metrics.get("judge", {})
        judge = judge_value if isinstance(judge_value, dict) else {}
        rows.append(
            {
                "name": run.name,
                "path": run.relative_path,
                "task": run.task_type,
                "dataset": run.dataset_name,
                "model": run.model_id,
                "status": "evaluated" if run.is_evaluated else "generation only",
                "predictions": metrics.get("n_predictions"),
                "evaluated": metrics.get("n_evaluated"),
                "errors": metrics.get("errors"),
                "accuracy": metrics.get("accuracy"),
                "BLEU": metrics.get("bleu"),
                "chrF": metrics.get("chrf"),
                "BERTScore F1": metrics.get("bertscore_f1_mean"),
                "judge pass rate": judge.get("pass_rate"),
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class DatasetResults:
    """One model's runs for a single dataset, split by decode strategy."""

    key: str
    label: str
    primary: EvaluationRun | None
    others: list[EvaluationRun] = field(default_factory=list)


@dataclass(frozen=True)
class ModelGroup:
    """Every discovered run for one model, grouped by dataset."""

    model_id: str
    datasets: dict[str, DatasetResults]


def group_by_model(runs: list[EvaluationRun]) -> dict[str, ModelGroup]:
    """Bucket runs by model, then by dataset, splitting greedy vs other runs."""
    by_model: dict[str, dict[str, list[EvaluationRun]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for run in runs:
        by_model[run.model_id][run.dataset_slug].append(run)

    groups: dict[str, ModelGroup] = {}
    for model_id, dataset_runs in by_model.items():
        datasets: dict[str, DatasetResults] = {}
        for dataset_slug, dataset_run_list in dataset_runs.items():
            greedy = [run for run in dataset_run_list if run.is_greedy]
            primary = greedy[0] if greedy else None
            others = [run for run in dataset_run_list if run is not primary]
            datasets[dataset_slug] = DatasetResults(
                key=dataset_slug,
                label=_dataset_label(dataset_slug),
                primary=primary,
                others=others,
            )
        groups[model_id] = ModelGroup(model_id=model_id, datasets=datasets)
    return groups


def _expand_leaderboard_columns(
    groups: dict[str, ModelGroup],
) -> list[tuple[str, str, str]]:
    """Expand the "mmlu" sentinel into one column per discovered subset."""
    columns: list[tuple[str, str, str]] = []
    for leaderboard_key, title, metric_kind in LEADERBOARD_SPEC:
        if metric_kind != "accuracy_group":
            columns.append((leaderboard_key, title, metric_kind))
            continue
        subset_slugs = sorted(
            {
                slug
                for group in groups.values()
                for slug in group.datasets
                if slug.startswith(leaderboard_key)
            }
        )
        columns.extend(
            (slug, _dataset_label(slug), "accuracy") for slug in subset_slugs
        )
    return columns


def leaderboard_dataframe(
    groups: dict[str, ModelGroup], inventory: dict[str, dict[str, Any]]
) -> pd.DataFrame:
    """Return one leaderboard row per model, columns = greedy dataset metrics."""
    columns_spec = _expand_leaderboard_columns(groups)
    accuracy_columns = [
        leaderboard_column_label(title, kind)
        for _, title, kind in columns_spec
        if kind == "accuracy"
    ]
    rows: list[dict[str, Any]] = []
    for model_id, group in sorted(groups.items()):
        row: dict[str, Any] = {
            "model_id": model_id,
            "model": model_display_name(model_id, inventory),
        }
        present = 0
        for leaderboard_key, title, metric_kind in columns_spec:
            value = _leaderboard_metric(group, leaderboard_key, metric_kind)
            row[leaderboard_column_label(title, metric_kind)] = value
            if value is not None:
                present += 1
        present_accuracy = [
            row[label] for label in accuracy_columns if row[label] is not None
        ]
        row["MCQA avg accuracy"] = (
            sum(present_accuracy) / len(present_accuracy) if present_accuracy else None
        )
        row["datasets"] = f"{present}/{len(columns_spec)}"
        rows.append(row)
    return pd.DataFrame(rows)


def leaderboard_column_label(section_title: str, metric_kind: str) -> str:
    """Return the leaderboard column header for a section title + metric kind."""
    return f"{section_title} ({_METRIC_UNIT_SUFFIX[metric_kind]})"


def _leaderboard_metric(
    group: ModelGroup, leaderboard_key: str, metric_kind: str
) -> float | None:
    results = group.datasets.get(leaderboard_key)
    if results is None or results.primary is None:
        return None
    metrics = results.primary.metrics
    if metric_kind == "accuracy":
        value = metrics.get("accuracy")
    elif metric_kind == "bleu":
        value = metrics.get("bleu")
    else:
        value = None
    return float(value) if value is not None else None


def load_significance_report(root: Path, model_id: str) -> dict[str, dict[str, Any]]:
    """Load a model's ``significance_vs_base.json`` (written by run-benchmark).

    Returns a mapping from dataset slug to its comparison record, or an empty
    mapping if the model has no base model, was not run via run-benchmark, or
    the base model has not been benchmarked into the same results root yet.
    """
    path = root / resource_slug(model_id) / "significance_vs_base.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    comparisons = payload.get("comparisons") if isinstance(payload, dict) else None
    if not isinstance(comparisons, list):
        return {}
    return {
        str(comparison["dataset"]): comparison
        for comparison in comparisons
        if isinstance(comparison, dict) and "dataset" in comparison
    }


def _dataset_label(dataset_slug: str) -> str:
    if dataset_slug in _DATASET_LABELS:
        return _DATASET_LABELS[dataset_slug]
    if dataset_slug.startswith("mmlu"):
        return "MMLU: " + dataset_slug.removeprefix("mmlu_").replace("_", " ").title()
    return dataset_slug.replace("_", " ").title()


def load_predictions(run: EvaluationRun) -> list[dict[str, Any]]:
    """Load valid JSON object rows from a run's prediction JSONL artifact."""
    path = run.directory / "predictions.jsonl"
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            records.append(row)
    return records


def prediction_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten prediction records into a compact table for browsing."""
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        metadata_value = record.get("metadata")
        metadata = metadata_value if isinstance(metadata_value, dict) else {}
        reference = record.get("reference")
        prediction = record.get("parsed_output") or record.get("raw_output") or ""
        error = record.get("error")
        if error:
            status = "error"
        elif reference is None:
            status = "not scored"
        elif str(prediction).strip() == str(reference).strip():
            status = "correct"
        else:
            status = "incorrect"
        text = (
            metadata.get("question")
            or metadata.get("source_text")
            or record.get("prompt", "")
        )
        rows.append(
            {
                "row": index,
                "record_id": str(record.get("record_id", "")),
                "run": record.get("run_index"),
                "seed": record.get("seed"),
                "status": status,
                "reference": reference,
                "prediction": prediction,
                "text": _compact_text(str(text)),
                "error": error,
            }
        )
    return pd.DataFrame(rows)


def load_judge_details(run: EvaluationRun) -> list[dict[str, Any]]:
    """Load optional item-level LLM-as-judge results."""
    path = run.directory / "judge_details.jsonl"
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _compact_text(value: str, limit: int = 180) -> str:
    value = " ".join(value.split())
    return value if len(value) <= limit else f"{value[: limit - 1]}…"
