"""API key and base URL resolution.

Key resolution order (first non-empty value wins):

1. the ``VELLRIA_API_KEY`` environment variable
2. ``config.json`` in the package root (``{"api_key": "vll_..."}``, gitignored)
3. a key passed in from a node (the Vellria API Key node or a widget)

Environment and config file come first on purpose: a key typed into a widget is
saved into the workflow JSON and travels with every exported or shared workflow.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PACKAGE_ROOT / "config.json"

DEFAULT_BASE_URL = "https://vellria.com"
KEY_PREFIX = "vll_"

SITE_URL = "https://vellria.com"
DOCS_URL = "https://vellria.com/en/docs"
API_KEYS_URL = "https://vellria.com/panel/api-keys"
BILLING_URL = "https://vellria.com/panel/billing"
GALLERY_URL = "https://vellria.com/panel/gallery"


class MissingAPIKey(RuntimeError):
    pass


def _read_config(path: Path | None = None) -> dict:
    path = path or CONFIG_PATH
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Vellria: could not read {path.name}: {exc}") from exc
    return data if isinstance(data, dict) else {}


def _clean(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def resolve_api_key(node_key: str | None = None, config_path: Path | None = None) -> str:
    """Return the API key following the documented order, or raise MissingAPIKey."""
    for candidate in (
        os.environ.get("VELLRIA_API_KEY"),
        _read_config(config_path).get("api_key"),
        node_key,
    ):
        key = _clean(candidate)
        if key:
            return key
    raise MissingAPIKey(
        "Vellria: no API key found. Set the VELLRIA_API_KEY environment variable, "
        f"or put {{\"api_key\": \"vll_...\"}} in {CONFIG_PATH}. "
        f"Create a key at {API_KEYS_URL}"
    )


def resolve_base_url(config_path: Path | None = None) -> str:
    """Base URL of the API host (without the ``/v1`` path)."""
    value = _clean(os.environ.get("VELLRIA_BASE_URL")) or _clean(
        _read_config(config_path).get("base_url")
    )
    return (value or DEFAULT_BASE_URL).rstrip("/")

