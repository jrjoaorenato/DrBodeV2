from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def read_model_inventory(path: Path) -> dict[str, dict[str, Any]]:
    """Best-effort read of a ``models.yaml``-shaped inventory's ``models`` map."""
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    if not isinstance(payload, dict):
        return {}
    models = payload.get("models")
    return models if isinstance(models, dict) else {}


def model_display_name(model_id: str, inventory: dict[str, dict[str, Any]]) -> str:
    """Return the human-readable model name from the inventory, or the id."""
    entry = inventory.get(model_id)
    if isinstance(entry, dict) and entry.get("name"):
        return str(entry["name"])
    return model_id


def model_base_id(model_id: str, inventory: dict[str, dict[str, Any]]) -> str | None:
    """Return the base model id for a fine-tuned model, if the inventory has one."""
    entry = inventory.get(model_id)
    if isinstance(entry, dict) and entry.get("base-model"):
        return str(entry["base-model"])
    return None
