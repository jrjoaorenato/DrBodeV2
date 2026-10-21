from pathlib import Path

import pytest
from pydantic import ValidationError

from drbode_eval.config import EvalRunConfig


def _base_config() -> dict:
    return {
        "name": "smoke",
        "output_dir": "results/smoke",
        "dataset": {"kind": "drbodebench", "split": "train"},
        "model": {"model_id": "qwen3-0.6b"},
    }


def test_greedy_generation_requires_single_run() -> None:
    config = _base_config()
    config["generation"] = {"do_sample": False, "num_runs": 2}

    with pytest.raises(ValidationError):
        EvalRunConfig.model_validate(config)


def test_translation_config_defaults_task_and_prompt() -> None:
    config = _base_config()
    config["dataset"] = {"kind": "translation", "translation_name": "opus"}

    parsed = EvalRunConfig.model_validate(config)

    assert parsed.evaluation.task_type == "translation"
    assert parsed.prompt.template_path is None
    assert parsed.model.inventory_path == Path("models.yaml")
