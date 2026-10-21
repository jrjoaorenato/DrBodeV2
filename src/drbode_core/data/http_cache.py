import hashlib
import logging
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

_DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "drbode_core" / "datasets"
_TIMEOUT_SECONDS = 60


def resolve_cached_path(location: str, cache_root: Path | None = None) -> Path:
    """Resolve a dataset location to a local file path.

    HTTP(S) URLs are downloaded once and cached by content hash of the URL;
    anything else is treated as an existing local path.

    Args:
        location: A local file path or an ``http(s)://`` URL.
        cache_root: Directory to cache downloads under. Defaults to
            ``~/.cache/drbode_core/datasets``.

    Returns:
        A local filesystem path to the resolved file.

    Raises:
        requests.HTTPError: If a URL download fails.
    """
    if not location.startswith(("http://", "https://")):
        return Path(location)

    root = cache_root or _DEFAULT_CACHE_ROOT
    root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(location.encode("utf-8")).hexdigest()[:16]
    suffix = Path(location.split("?", maxsplit=1)[0]).suffix or ".bin"
    destination = root / f"{digest}{suffix}"
    if destination.is_file():
        return destination

    logger.info("Downloading %s to %s", location, destination)
    response = requests.get(location, timeout=_TIMEOUT_SECONDS)
    response.raise_for_status()
    destination.write_bytes(response.content)
    return destination
