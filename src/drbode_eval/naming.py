from __future__ import annotations

import re


def resource_slug(value: str) -> str:
    """Return a filesystem-safe slug for a model or dataset identifier."""
    resource_name = value.rstrip("/").rsplit("/", maxsplit=1)[-1]
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", resource_name).strip("-._")
    if not slug:
        raise ValueError(f"Could not derive a safe name from '{value}'.")
    return slug.lower()
