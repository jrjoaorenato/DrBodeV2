from __future__ import annotations

import hashlib
import logging
import random
import statistics
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tqdm import tqdm

from drbode_core.config import load_model_inventory
from drbode_core.data import (
    DiscursiveLoader,
    DrBodeBenchLoader,
    FrenchMedMCQALoader,
    HeadQALoader,
    HealthQABRLoader,
    MedExpQALoader,
    MedQALoader,
    MRRateDatasetLoader,
    PeruMedQALoader,
    PubMedQALoader,
    SwedishMedQALoader,
    TranslationDatasetLoader,
)
from drbode_core.data.base_loader import DataItem
from drbode_core.data.perumedqa_loader import DEFAULT_PERUMEDQA_URL
from drbode_core.data.swedish_medqa_loader import DEFAULT_SWEDISH_MEDQA_URL
from drbode_core.models.qwen_wrapper import QwenWrapper
from drbode_core.models.translate_gemma_wrapper import TranslateGemmaWrapper
from drbode_core.prompts.manager import PromptManager
from drbode_eval.artifacts import PredictionRecord, write_json, write_jsonl
from drbode_eval.config import EvalRunConfig, dump_config
from drbode_eval.generation.parsing import parse_mcqa_answer
from drbode_eval.provenance import collect_provenance, hash_json

logger = logging.getLogger(__name__)

_MCQA_SYSTEM_PROMPT = (
    "Você é um especialista médico rigoroso. Responda APENAS com a letra da "
    "alternativa correta (A, B, C, D ou E). Não forneça explicações."
)

_DISCURSIVE_SYSTEM_PROMPT = (
    "Você é um especialista médico. Responda à questão a seguir de forma "
    "discursiva, completa e fundamentada."
)

_TRANSLATION_SYSTEM_PROMPT = (
    "You are an expert translator.\n"
    "Translate the following text from English to Brazilian Portuguese.\n"
    "Produce a fluent, accurate, and natural-sounding translation.\n"
    "Preserve the original meaning, tone, and style.\n"
    "Do not add explanations, notes, or any text beyond the translation itself."
)


class InferenceRunner:
    """Runs configured generation and writes artifact-first outputs."""

    def __init__(self, config: EvalRunConfig) -> None:
        """Initialize the runner.

        Args:
            config: Resolved evaluation run configuration.
        """
        self.config = config

    @property
    def output_dir(self) -> Path:
        """Return the configured artifact directory."""
        return self.config.output_dir

    def run(self) -> Path:
        """Run inference and write predictions/provenance artifacts.

        Returns:
            Path to the written ``predictions.jsonl`` file.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        config_dict = dump_config(self.config)
        write_json(self.output_dir / "config.resolved.json", config_dict)
        write_json(
            self.output_dir / "provenance.json",
            collect_provenance(config_dict),
        )

        dataset = list(self._load_dataset())
        _reset_cuda_peak_memory()
        load_started = time.perf_counter()
        model = self._load_model()
        _synchronize_cuda()
        model_load_seconds = time.perf_counter() - load_started

        generation_started = time.perf_counter()
        records = list(self._generate_records(dataset, model))
        _synchronize_cuda()
        generation_seconds = time.perf_counter() - generation_started

        predictions_path = self.output_dir / "predictions.jsonl"
        write_jsonl(predictions_path, records)
        write_json(
            self.output_dir / "runtime.json",
            _runtime_report(
                model=model,
                records=records,
                model_load_seconds=model_load_seconds,
                generation_seconds=generation_seconds,
            ),
        )
        logger.info("Wrote %d predictions to %s", len(records), predictions_path)
        return predictions_path

    def _load_dataset(self) -> list[DataItem]:
        dataset_cfg = self.config.dataset
        if dataset_cfg.kind == "drbodebench":
            dataset = list(
                DrBodeBenchLoader(
                    dataset_path=dataset_cfg.path or "recogna-nlp/drbodebench",
                    split=dataset_cfg.split,
                )
            )
        elif dataset_cfg.kind == "discursive":
            dataset = list(
                DiscursiveLoader(
                    dataset_path=dataset_cfg.path or "data/drbodebench-discursivo.json",
                    split=dataset_cfg.split,
                )
            )
        elif dataset_cfg.kind == "healthqa_br":
            dataset = list(
                HealthQABRLoader(
                    dataset_path=dataset_cfg.path or "Larxel/healthqa-br",
                    split=dataset_cfg.split,
                    exclude_sources=dataset_cfg.exclude_sources or None,
                )
            )
        elif dataset_cfg.kind == "medqa":
            dataset = list(
                MedQALoader(
                    dataset_path=dataset_cfg.path or "openlifescienceai/medqa",
                    split=dataset_cfg.split,
                )
            )
        elif dataset_cfg.kind == "pubmedqa":
            dataset = list(
                PubMedQALoader(
                    dataset_path=dataset_cfg.path or "openlifescienceai/pubmedqa",
                    split=dataset_cfg.split,
                )
            )
        elif dataset_cfg.kind == "translation":
            assert dataset_cfg.name is not None
            dataset = list(
                TranslationDatasetLoader(
                    dataset_name=dataset_cfg.name,
                    split=dataset_cfg.split,
                    source_file=dataset_cfg.source_file,
                    reference_file=dataset_cfg.reference_file,
                )
            )
        elif dataset_cfg.kind == "mrrate":
            dataset = list(
                MRRateDatasetLoader(
                    dataset_path=dataset_cfg.path or "data/reports",
                    split=dataset_cfg.split,
                    report_fields=dataset_cfg.report_fields,
                )
            )
        elif dataset_cfg.kind == "headqa":
            assert dataset_cfg.language is not None
            dataset = list(
                HeadQALoader(
                    dataset_path=dataset_cfg.path or "dvilares/head_qa",
                    split=dataset_cfg.split,
                    language=dataset_cfg.language,
                )
            )
        elif dataset_cfg.kind == "frenchmedmcqa":
            dataset = list(
                FrenchMedMCQALoader(
                    dataset_path=dataset_cfg.path or "qanastek/frenchmedmcqa",
                    split=dataset_cfg.split,
                )
            )
        elif dataset_cfg.kind == "perumedqa":
            dataset = list(
                PeruMedQALoader(
                    dataset_path=dataset_cfg.path or DEFAULT_PERUMEDQA_URL,
                    split=dataset_cfg.split,
                )
            )
        elif dataset_cfg.kind == "medexpqa":
            assert dataset_cfg.language is not None
            dataset = list(
                MedExpQALoader(
                    dataset_path=dataset_cfg.path or "HiTZ/MedExpQA",
                    split=dataset_cfg.split,
                    language=dataset_cfg.language,
                )
            )
        elif dataset_cfg.kind == "medqa_swe":
            dataset = list(
                SwedishMedQALoader(
                    dataset_path=dataset_cfg.path or DEFAULT_SWEDISH_MEDQA_URL,
                    split=dataset_cfg.split,
                )
            )
        else:
            raise ValueError(f"Unsupported dataset kind: {dataset_cfg.kind}")

        if dataset_cfg.shuffle_seed is not None:
            rng = random.Random(dataset_cfg.shuffle_seed)
            rng.shuffle(dataset)
        if dataset_cfg.max_samples is not None:
            dataset = dataset[: dataset_cfg.max_samples]
        return dataset

    def _load_model(self) -> Any:
        model_cfg = self.config.model
        inventory = load_model_inventory(str(model_cfg.inventory_path))
        wrapper = model_cfg.wrapper
        if wrapper == "auto":
            model_id_lower = model_cfg.model_id.lower()
            if "translategemma" in model_id_lower:
                wrapper = "translategemma"
            elif "gpt-" in model_id_lower or "gpt4" in model_id_lower:
                wrapper = "openai"
            else:
                wrapper = "qwen"

        if wrapper == "translategemma":
            return TranslateGemmaWrapper(
                model_id=model_cfg.model_id,
                model_inventory=inventory,
                device=model_cfg.device,
            )
        if wrapper == "qwen":
            return QwenWrapper(
                model_id=model_cfg.model_id,
                model_inventory=inventory,
                device=model_cfg.device,
                thinking_mode=model_cfg.thinking_mode,
            )
        if wrapper == "openai":
            # Only needed to evaluate OpenAI models; imported lazily.
            from drbode_core.models.openai_wrapper import OpenAIWrapper

            return OpenAIWrapper(
                model_id=model_cfg.model_id,
                model_inventory=inventory,
                device=model_cfg.device,
                thinking_mode=model_cfg.thinking_mode,
                api_key_env=model_cfg.api_key_env,
            )
        raise ValueError(f"Unsupported model wrapper: {wrapper}")

    def _generate_records(
        self,
        dataset: list[DataItem],
        model: Any,
    ) -> Iterable[PredictionRecord]:
        for run_index in range(self.config.generation.num_runs):
            seed = self.config.generation.seed_for_run(run_index)
            _set_generation_seed(seed)
            for item in tqdm(dataset, desc=f"Generating run {run_index + 1}"):
                yield self._generate_one(item=item, model=model, run_index=run_index)

    def _generate_one(
        self,
        item: DataItem,
        model: Any,
        run_index: int,
    ) -> PredictionRecord:
        seed = self.config.generation.seed_for_run(run_index)
        prompt = self._render_prompt(item)
        reference = _reference_for_item(item)
        raw_output = ""
        parsed_output: str | None = None
        error: str | None = None
        inference_started = time.perf_counter()

        try:
            _synchronize_cuda()
            inference_started = time.perf_counter()
            raw_output = model.generate_text(
                prompt,
                max_new_tokens=self.config.generation.max_new_tokens,
                do_sample=self.config.generation.do_sample,
                temperature=self.config.generation.temperature,
                top_p=self.config.generation.top_p,
            )
            parsed_output = self._parse_output(item, raw_output)
        except Exception as exc:
            logger.exception("Generation failed for item %s", item.get("id"))
            error = f"{exc.__class__.__name__}: {exc}"
        finally:
            _synchronize_cuda()
            inference_seconds = time.perf_counter() - inference_started

        record_payload = {
            "record_id": str(item.get("id")),
            "run_index": run_index,
            "seed": seed,
            "raw_output": raw_output,
            "parsed_output": parsed_output,
            "reference": reference,
            "error": error,
        }
        metadata = dict(item.get("metadata", {}))
        metadata["inference_seconds"] = inference_seconds
        # Keep enough of the source item in the artifact to make a completed
        # evaluation inspectable without having to reload the dataset (which
        # may be remote, mutable, or unavailable on the machine hosting a
        # results viewer).  The fields live under ``metadata`` so the stable
        # PredictionRecord schema remains backwards compatible.
        if "question" in item:
            metadata["question"] = str(item["question"])
        choices = _choices_for_item(item)
        if choices:
            metadata["choices"] = choices
        if "source_text" in item:
            metadata["source_text"] = item["source_text"]

        return PredictionRecord(
            prediction_id=hash_json(record_payload),
            record_id=str(item.get("id")),
            run_index=run_index,
            seed=seed,
            task_type=str(item.get("task_type", self.config.evaluation.task_type)),
            dataset=self._dataset_metadata(),
            model=self._model_metadata(),
            prompt=prompt,
            raw_output=raw_output,
            parsed_output=parsed_output,
            reference=reference,
            metadata=metadata,
            error=error,
        )

    def _render_prompt(self, item: DataItem) -> str:
        if self.config.evaluation.task_type == "translation":
            if self._effective_wrapper() == "translategemma":
                return str(item["source_text"]).strip()
            system_prompt = (
                self.config.prompt.system_prompt or _TRANSLATION_SYSTEM_PROMPT
            )
            return f"{system_prompt}\n\n{item['source_text']}".strip()

        if self.config.evaluation.task_type == "discursive":
            return self._render_discursive_prompt(item)

        choices = _choices_for_item(item)
        question = str(item.get("question", ""))
        if self.config.dataset.shuffle_options and choices:
            choices, _ = _shuffled_choice_view(
                choices=choices,
                seed=self.config.generation.seed,
                item_id=str(item.get("id")),
            )

        if self.config.prompt.template_path is None:
            return _render_default_mcqa_prompt(question, choices)

        manager = PromptManager(template_folder=str(self.config.prompt.template_folder))
        return manager.render(
            self.config.prompt.template_path,
            question=question,
            choices=choices,
        )

    def _render_discursive_prompt(self, item: DataItem) -> str:
        question = str(item.get("question", ""))
        image_description = _image_description_for_item(item)
        if self.config.prompt.template_path is None:
            prompt = f"{_DISCURSIVE_SYSTEM_PROMPT}\n\nQuestão:\n{question}\n"
            if image_description:
                prompt += f"\nDescrição da(s) imagem(ns):\n{image_description}\n"
            return f"{prompt}\nResposta:".strip()

        manager = PromptManager(template_folder=str(self.config.prompt.template_folder))
        return manager.render(
            self.config.prompt.template_path,
            question=question,
            image_description=image_description,
        )

    def _parse_output(self, item: DataItem, raw_output: str) -> str:
        if self.config.evaluation.task_type in ("translation", "discursive"):
            return raw_output.strip()
        valid_choices = "".join(_choices_for_item(item).keys()) or "ABCDE"
        parsed = parse_mcqa_answer(raw_output, valid_choices=valid_choices)
        if self.config.dataset.shuffle_options:
            _, mapping = _shuffled_choice_view(
                choices=_choices_for_item(item),
                seed=self.config.generation.seed,
                item_id=str(item.get("id")),
            )
            return mapping.get(parsed, parsed)
        return parsed

    def _dataset_metadata(self) -> dict[str, Any]:
        return {
            "kind": self.config.dataset.kind,
            "name": self.config.dataset.name,
            "split": self.config.dataset.split,
            "path": self.config.dataset.path,
        }

    def _model_metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.config.model.model_id,
            "inventory_path": str(self.config.model.inventory_path),
            "wrapper": self._effective_wrapper(),
            "thinking_mode": self.config.model.thinking_mode,
        }

    def _effective_wrapper(self) -> str:
        wrapper = self.config.model.wrapper
        if wrapper != "auto":
            return wrapper
        model_id_lower = self.config.model.model_id.lower()
        if "translategemma" in model_id_lower:
            return "translategemma"
        if "gpt-" in model_id_lower or "gpt4" in model_id_lower:
            return "openai"
        return "qwen"


def _runtime_report(
    *,
    model: Any,
    records: list[PredictionRecord],
    model_load_seconds: float,
    generation_seconds: float,
) -> dict[str, Any]:
    """Build hardware/runtime measurements for efficiency comparisons."""
    latencies = [
        float(record.metadata["inference_seconds"])
        for record in records
        if record.metadata.get("inference_seconds") is not None
    ]
    model_metadata: dict[str, Any] = {}
    metadata_fn = getattr(model, "runtime_metadata", None)
    if callable(metadata_fn):
        model_metadata = metadata_fn()
    return {
        "model": model_metadata,
        "model_load_seconds": model_load_seconds,
        "generation_seconds": generation_seconds,
        "n_predictions": len(records),
        "predictions_per_second": (
            len(records) / generation_seconds if generation_seconds > 0 else None
        ),
        "latency_seconds": {
            "mean": statistics.fmean(latencies) if latencies else None,
            "median": statistics.median(latencies) if latencies else None,
            "p95": _percentile(latencies, 0.95) if latencies else None,
        },
        "cuda_peak_memory": _cuda_peak_memory(),
    }


def _percentile(values: list[float], quantile: float) -> float:
    """Return a linearly interpolated percentile without an extra dependency."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _synchronize_cuda() -> None:
    """Synchronize available CUDA devices so wall-clock timings are accurate."""
    try:
        import torch

        if torch.cuda.is_available():
            for device_index in range(torch.cuda.device_count()):
                torch.cuda.synchronize(device_index)
    except (ImportError, RuntimeError):
        return


def _reset_cuda_peak_memory() -> None:
    """Reset peak CUDA counters immediately before model loading."""
    try:
        import torch

        if torch.cuda.is_available():
            for device_index in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(device_index)
    except (ImportError, RuntimeError):
        return


def _cuda_peak_memory() -> dict[str, dict[str, int]]:
    """Return per-device peak allocated/reserved CUDA bytes."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {}
        return {
            f"cuda:{device_index}": {
                "allocated_bytes": int(torch.cuda.max_memory_allocated(device_index)),
                "reserved_bytes": int(torch.cuda.max_memory_reserved(device_index)),
            }
            for device_index in range(torch.cuda.device_count())
        }
    except (ImportError, RuntimeError):
        return {}


def _choices_for_item(item: DataItem) -> dict[str, str]:
    choices = item.get("choices") or item.get("alternativas") or {}
    if isinstance(choices, dict):
        return {str(key).upper(): str(value) for key, value in choices.items()}
    return {}


def _image_description_for_item(item: DataItem) -> str:
    metadata = item.get("metadata", {})
    if not metadata.get("contains_img"):
        return ""
    description = metadata.get("img_description")
    if isinstance(description, (list, tuple)):
        return "\n".join(str(part) for part in description if part)
    return str(description) if description else ""


def _reference_for_item(item: DataItem) -> str | None:
    if "reference_text" in item:
        return str(item.get("reference_text", ""))
    answer = item.get("answer", item.get("resposta"))
    return str(answer).strip().upper() if answer is not None else None


def _render_default_mcqa_prompt(question: str, choices: dict[str, str]) -> str:
    prompt = f"{_MCQA_SYSTEM_PROMPT}\n\nQuestão:\n{question}\n\n"
    for letter, text in choices.items():
        prompt += f"{letter}) {text}\n"
    return f"{prompt}\nResposta (apenas a letra):".strip()


def _shuffled_choice_view(
    choices: dict[str, str],
    seed: int,
    item_id: str,
) -> tuple[dict[str, str], dict[str, str]]:
    items = list(choices.items())
    digest = hashlib.sha256(f"{seed}:{item_id}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    rng.shuffle(items)
    displayed: dict[str, str] = {}
    mapping: dict[str, str] = {}
    for new_letter, (original_letter, text) in zip("ABCDE", items, strict=False):
        displayed[new_letter] = text
        mapping[new_letter] = original_letter
    return displayed, mapping


def _set_generation_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        import transformers

        transformers.set_seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
