from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import socket
import subprocess
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

_LIBRARIES = (
    "torch",
    "transformers",
    "datasets",
    "evaluate",
    "peft",
    "accelerate",
    "bitsandbytes",
    "sacrebleu",
    "sklearn",
    "statsmodels",
)

_SAFE_ENV_VARS = (
    "CUDA_VISIBLE_DEVICES",
    "HF_HUB_OFFLINE",
    "LOCAL_RANK",
    "RANK",
    "TOKENIZERS_PARALLELISM",
    "TRANSFORMERS_VERBOSITY",
    "WORLD_SIZE",
)


def collect_provenance(config: dict[str, Any]) -> dict[str, Any]:
    """Collect run provenance for trackability.

    Args:
        config: Resolved configuration dictionary.

    Returns:
        JSON-serializable provenance metadata.
    """
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_hash": hash_json(config),
        "host": _hostname(),
        "user": os.environ.get("USER") or os.environ.get("USERNAME"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git": _git_info(),
        "libraries": _library_versions(),
        "env": {key: os.environ[key] for key in _SAFE_ENV_VARS if key in os.environ},
    }


def hash_json(data: dict[str, Any]) -> str:
    """Create a stable SHA-256 hash for a JSON-like mapping."""
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _hostname() -> str | None:
    try:
        return socket.gethostname()
    except OSError:
        return None


def _git_info() -> dict[str, Any]:
    commit = _run_git(["rev-parse", "HEAD"])
    if commit is None:
        return {}
    return {
        "commit": commit,
        "branch": _run_git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(_run_git(["status", "--porcelain"])),
    }


def _run_git(args: list[str]) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (
        FileNotFoundError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ):
        return None
    return result.stdout.strip() or None


def _library_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in _LIBRARIES:
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", None)
        except ImportError:
            versions[name] = None
    return versions
