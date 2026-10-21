from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PredictionRecord(BaseModel):
    """Single generation artifact row."""

    model_config = ConfigDict(extra="forbid")

    prediction_id: str
    record_id: str
    run_index: int
    seed: int
    task_type: str
    dataset: dict[str, Any]
    model: dict[str, Any]
    prompt: str
    raw_output: str
    parsed_output: str | None = None
    reference: str | None = None
    confidence: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Write deterministic pretty JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )


def append_jsonl(path: Path, records: Iterable[PredictionRecord]) -> None:
    """Append prediction records to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(
                    record.model_dump(mode="json"),
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                )
            )
            handle.write("\n")


def write_jsonl(path: Path, records: Iterable[PredictionRecord]) -> None:
    """Write prediction records to a JSONL file, replacing existing content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")
    append_jsonl(path, records)


def read_jsonl(path: Path) -> Iterator[PredictionRecord]:
    """Read prediction records from JSONL."""
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    yield PredictionRecord.model_validate_json(line)
                except ValueError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
