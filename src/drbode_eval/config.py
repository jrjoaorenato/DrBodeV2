from __future__ import annotations

from pathlib import Path
from string import Template
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    field_validator,
    model_validator,
)

from drbode_eval.naming import resource_slug

DatasetKind = Literal[
    "drbodebench",
    "discursive",
    "frenchmedmcqa",
    "headqa",
    "healthqa_br",
    "medexpqa",
    "medqa",
    "medqa_swe",
    "mrrate",
    "perumedqa",
    "pubmedqa",
    "translation",
]
_HEADQA_LANGUAGES = frozenset({"en", "es"})
_MEDEXPQA_LANGUAGES = frozenset({"en", "es", "fr", "it"})
ModelWrapper = Literal["auto", "qwen", "translategemma", "openai"]
TaskType = Literal["mcqa", "translation", "discursive"]
JudgeProvider = Literal["openai", "gemini", "local"]


class StrictModel(BaseModel):
    """Pydantic base model that rejects unknown configuration keys."""

    model_config = ConfigDict(extra="forbid")


_TRANSLATION_NAMES = frozenset({"flores", "opus", "wmt24biomed"})


class DatasetConfig(StrictModel):
    """Evaluation dataset configuration.

    ``path`` is where a dataset is loaded from (an HF repo id or local
    path) and is the only location field the loaders themselves read.
    ``name`` selects a variant within ``kind`` when a kind has more than
    one (currently only ``translation``, one of flores/opus/wmt24biomed);
    leave it unset for every other kind.
    """

    kind: DatasetKind
    name: str | None = None
    split: str = "train"
    path: str | None = None
    source_file: Path | None = None
    reference_file: Path | None = None
    report_fields: list[str] | None = None
    max_samples: PositiveInt | None = None
    shuffle_seed: int | None = None
    exclude_sources: list[str] = Field(default_factory=list)
    shuffle_options: bool = False
    language: str | None = None

    @model_validator(mode="after")
    def _translation_fields(self) -> DatasetConfig:
        if self.kind == "translation":
            if self.name not in _TRANSLATION_NAMES:
                raise ValueError(
                    f"dataset.name must be one of {sorted(_TRANSLATION_NAMES)} "
                    "for translation."
                )
            if self.name == "wmt24biomed" and self.source_file is None:
                raise ValueError("dataset.source_file is required for wmt24biomed.")
        if self.kind == "mrrate" and self.path is None:
            raise ValueError("dataset.path (MRRate base dir) is required for mrrate.")
        if self.kind == "headqa" and self.language not in _HEADQA_LANGUAGES:
            raise ValueError(
                f"dataset.language must be one of {sorted(_HEADQA_LANGUAGES)} "
                "for headqa."
            )
        if self.kind == "medexpqa" and self.language not in _MEDEXPQA_LANGUAGES:
            raise ValueError(
                f"dataset.language must be one of {sorted(_MEDEXPQA_LANGUAGES)} "
                "for medexpqa."
            )
        return self


def dataset_slug(dataset: DatasetConfig) -> str:
    """Return a stable slug identifying a dataset config for naming/paths."""
    if dataset.kind == "translation":
        return f"translation_{dataset.name}"
    if dataset.kind == "medqa":
        identifier = (dataset.path or "").lower()
        if "mmlu" in identifier:
            return resource_slug(dataset.path or "mmlu")
        return "medqa"
    if dataset.kind in ("headqa", "medexpqa"):
        return f"{dataset.kind}_{dataset.language}"
    return dataset.kind


class ModelConfig(StrictModel):
    """Model loading configuration."""

    model_id: str
    inventory_path: Path = Path("models.yaml")
    wrapper: ModelWrapper = "auto"
    device: str | None = None
    thinking_mode: bool = False
    # Env var holding the API key for API-based wrappers (currently ``openai``);
    # ignored by local-weights wrappers. Populated from a ``.env`` file if present.
    api_key_env: str = "OPENAI_API_KEY"


class PromptConfig(StrictModel):
    """Prompt rendering configuration."""

    template_folder: Path = Path("src/drbode_core/prompts")
    template_path: str | None = "qa_mc_zs.j2"
    system_prompt: str | None = None


class GenerationConfig(StrictModel):
    """Text generation configuration."""

    do_sample: bool = False
    num_runs: PositiveInt = 1
    seed: int = 42
    max_new_tokens: PositiveInt = 5
    temperature: Annotated[float, Field(gt=0.0)] = 1.0
    top_p: Annotated[float, Field(gt=0.0, le=1.0)] = 1.0

    @model_validator(mode="after")
    def _sampling_runs(self) -> GenerationConfig:
        if not self.do_sample and self.num_runs != 1:
            raise ValueError("generation.num_runs must be 1 when do_sample=false.")
        return self

    def seed_for_run(self, run_index: int) -> int:
        """Return the deterministic seed for a zero-based run index."""
        return self.seed + run_index


class JudgeConfig(StrictModel):
    """LLM-as-judge configuration for discursive evaluation."""

    enabled: bool = True
    provider: JudgeProvider = "openai"
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    threshold: Annotated[float, Field(ge=0.0, le=1.0)] = 0.5
    max_tokens: PositiveInt = 1024
    template_path: str = "qa_discursive_judge.j2"
    template_folder: Path = Path("src/drbode_core/prompts")
    inventory_path: Path = Path("models.yaml")


class EvaluationConfig(StrictModel):
    """Metric computation configuration."""

    task_type: TaskType = "mcqa"
    n_bins: PositiveInt = 10
    bootstrap_samples: PositiveInt = 1000
    use_comet: bool = False
    bertscore_model: str = "neuralmind/bert-base-portuguese-cased"
    bertscore_layer: PositiveInt = 9
    bertscore_idf: bool = False
    bertscore_max_length: PositiveInt = 512
    judge: JudgeConfig | None = None


class EvalRunConfig(StrictModel):
    """Top-level evaluation run configuration."""

    name: str
    output_dir: Path = Path("results/eval")
    dataset: DatasetConfig
    model: ModelConfig
    prompt: PromptConfig = Field(default_factory=PromptConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    @model_validator(mode="after")
    def _dataset_task_consistency(self) -> EvalRunConfig:
        if self.dataset.kind in ("translation", "mrrate"):
            self.evaluation.task_type = "translation"
            if self.prompt.template_path == "qa_mc_zs.j2":
                self.prompt.template_path = None
        if self.dataset.kind == "discursive":
            self.evaluation.task_type = "discursive"
            if self.prompt.template_path == "qa_mc_zs.j2":
                self.prompt.template_path = "qa_discursive_zs.j2"
        return self

    @model_validator(mode="after")
    def _substitute_model_placeholders(self) -> EvalRunConfig:
        """Fill placeholders in ``name``/``output_dir`` from this config itself.

        Supports ``${model_id}``, ``${model_slug}`` and ``${dataset}``. Lets
        one config file be reused across models or dataset variants (e.g.
        swapping ``model.model_id`` or ``dataset.language`` between runs)
        without hand-editing ``name``/``output_dir`` to avoid overwriting a
        previous run's results. A no-op for configs that don't use the
        placeholders.
        """
        placeholders = {
            "model_id": self.model.model_id,
            "model_slug": resource_slug(self.model.model_id),
            "dataset": dataset_slug(self.dataset),
        }
        self.name = Template(self.name).safe_substitute(placeholders)
        self.output_dir = Path(
            Template(str(self.output_dir)).safe_substitute(placeholders)
        )
        return self


class EvalMatrixConfig(StrictModel):
    """Configuration for a model sweep or model/dataset Cartesian product."""

    base_config: Path
    output_dir: Path = Path("results/eval/matrix")
    models: list[str] = Field(min_length=1)
    datasets: list[str] = Field(default_factory=list)
    continue_on_error: bool = True

    @field_validator("models", "datasets")
    @classmethod
    def _non_empty_unique_values(cls, values: list[str]) -> list[str]:
        """Strip matrix values and reject blanks or duplicates."""
        normalized = [value.strip() for value in values]
        if any(not value for value in normalized):
            raise ValueError("Matrix values cannot be blank.")
        if len(normalized) != len(set(normalized)):
            raise ValueError("Matrix values must be unique.")
        return normalized


class EvalBenchmarkConfig(StrictModel):
    """A fixed suite of dataset configs run for one model."""

    output_dir: Path = Path("results/eval")
    datasets: list[Path] = Field(min_length=1)
    continue_on_error: bool = True


class ConfigError(ValueError):
    """Raised when an evaluation config cannot be loaded."""


def load_eval_config(path: Path) -> EvalRunConfig:
    """Load an evaluation config from YAML or JSON.

    Args:
        path: Configuration file path.

    Returns:
        Parsed evaluation config.

    Raises:
        ConfigError: If the file cannot be read or parsed.
    """
    raw = _load_yaml_mapping(path)
    return EvalRunConfig.model_validate(raw)


def load_eval_matrix_config(path: Path) -> EvalMatrixConfig:
    """Load an evaluation matrix from YAML or JSON.

    Relative ``base_config`` paths are resolved from the matrix file directory.

    Args:
        path: Matrix configuration file path.

    Returns:
        Parsed evaluation matrix configuration.

    Raises:
        ConfigError: If the file cannot be read or parsed.
    """
    config = EvalMatrixConfig.model_validate(_load_yaml_mapping(path))
    if not config.base_config.is_absolute():
        config.base_config = path.parent / config.base_config
    return config


def load_eval_benchmark_config(path: Path) -> EvalBenchmarkConfig:
    """Load a benchmark suite (list of dataset configs) from YAML or JSON.

    Relative dataset paths are resolved from the benchmark file directory.

    Args:
        path: Benchmark configuration file path.

    Returns:
        Parsed benchmark configuration.

    Raises:
        ConfigError: If the file cannot be read or parsed.
    """
    config = EvalBenchmarkConfig.model_validate(_load_yaml_mapping(path))
    config.datasets = [
        dataset_path if dataset_path.is_absolute() else path.parent / dataset_path
        for dataset_path in config.datasets
    ]
    return config


def dump_config(config: EvalRunConfig) -> dict[str, Any]:
    """Return a JSON-serializable config dictionary."""
    return config.model_dump(mode="json")


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read a YAML file and require a top-level mapping."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"Could not read config file: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in config file: {path}") from exc

    if not isinstance(raw, dict):
        raise ConfigError("Evaluation config must be a mapping.")
    return raw
