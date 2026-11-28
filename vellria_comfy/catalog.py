"""Model catalog: ``GET /v1/models`` with a local cache and a bundled snapshot.

Load order at ComfyUI startup:

1. live ``GET /v1/models`` (timeout <= 5 s); on success it is written to
   ``cache/models.json`` in the package root
2. the cached copy from an earlier successful run
3. ``vellria_comfy/data/models_snapshot.json`` shipped with the package

Nothing here raises on network failure; startup must never break.

Catalog shape (per model): ``{id, label, kind, text: <mode>, reference: <mode>,
subject?: <mode>}``. The ``text`` mode applies when no reference image is sent,
``reference`` when at least one is. Image modes list ``sizes`` (``{id, ratio,
tier, credits}``), ``default_size`` and ``parameters``; video modes list
``resolutions``, ``default_resolution``, ``min_duration``/``max_duration``,
optional ``durations``, ``ratios`` (or null) and ``parameters``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from .config import PACKAGE_ROOT

log = logging.getLogger("vellria")

CACHE_PATH = PACKAGE_ROOT / "cache" / "models.json"
SNAPSHOT_PATH = Path(__file__).resolve().parent / "data" / "models_snapshot.json"

AUTO = "auto"

_catalog: Optional[dict] = None
_source: str = "none"


def _valid(data) -> bool:
    return (
        isinstance(data, dict)
        and isinstance(data.get("image"), list)
        and isinstance(data.get("video"), list)
        and all(isinstance(m, dict) and isinstance(m.get("id"), str) for m in data["image"] + data["video"])
    )


def _read(path: Path) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if _valid(data) else None


def _write_cache(data: dict, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"image": data["image"], "video": data["video"]}, fh)
        tmp.replace(path)
    except OSError as exc:
        log.warning("Vellria: could not write model cache: %s", exc)


def load_catalog(client=None, timeout: float = 5.0, cache_path: Path = CACHE_PATH,
                 snapshot_path: Path = SNAPSHOT_PATH) -> tuple[dict, str]:
    """Return ``(catalog, source)`` where source is ``live``, ``cache`` or ``snapshot``."""
    if client is not None:
        try:
            data = client.list_models(timeout=min(timeout, 5.0))
            if _valid(data):
                _write_cache(data, cache_path)
                return {"image": data["image"], "video": data["video"]}, "live"
            log.warning("Vellria: /v1/models returned an unexpected shape; using a local list")
        except Exception as exc:  # network, JSON, anything: fall back quietly
            log.warning("Vellria: could not fetch the model list (%s); using a local list", exc)
    cached = _read(cache_path)
    if cached is not None:
        return cached, "cache"
    snap = _read(snapshot_path)
    if snap is not None:
        return snap, "snapshot"
    return {"image": [], "video": []}, "empty"


def init_catalog(client=None, timeout: float = 5.0) -> dict:
    global _catalog, _source
    _catalog, _source = load_catalog(client, timeout)
    log.info("Vellria: %d image and %d video models (%s)", len(_catalog["image"]), len(_catalog["video"]), _source)
    return _catalog


def get_catalog() -> dict:
    if _catalog is None:
        return init_catalog(None)
    return _catalog


def set_catalog(data: dict, source: str = "test") -> None:
    global _catalog, _source
    _catalog, _source = data, source


def model_ids(kind: str, catalog: Optional[dict] = None) -> list[str]:
    catalog = catalog or get_catalog()
    return [m["id"] for m in catalog.get(kind, [])]


def find_model(kind: str, model_id: str, catalog: Optional[dict] = None) -> Optional[dict]:
    catalog = catalog or get_catalog()
    for m in catalog.get(kind, []):
        if m.get("id") == model_id:
            return m
    return None


def mode_spec(model: dict, with_reference: bool) -> dict:
    return model.get("reference" if with_reference else "text") or {}


def declared_params(spec: dict) -> dict:
    return {p["name"]: p for p in spec.get("parameters") or [] if isinstance(p, dict) and "name" in p}


# -- option lists for the node widgets -------------------------------------------

def _ordered_unique(values) -> list[str]:
    seen, out = set(), []
    for v in values:
        if v and v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _tier_key(tier: str) -> float:
    try:
        return float(tier.rstrip("Kk"))
    except ValueError:
        return 1e9


COMMON_RATIOS = ["1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "21:9", "adaptive"]


def image_ratio_options(catalog: Optional[dict] = None) -> list[str]:
    catalog = catalog or get_catalog()
    found = _ordered_unique(
        s.get("ratio") for m in catalog["image"] for k in ("text", "reference")
        for s in (m.get(k) or {}).get("sizes") or []
    )
    rest = [r for r in found if r not in COMMON_RATIOS]
    return [AUTO] + [r for r in COMMON_RATIOS if r in found] + rest


def image_tier_options(catalog: Optional[dict] = None) -> list[str]:
    catalog = catalog or get_catalog()
    tiers = _ordered_unique(
        s.get("tier") for m in catalog["image"] for k in ("text", "reference")
        for s in (m.get(k) or {}).get("sizes") or []
    )
    return [AUTO] + sorted(tiers, key=_tier_key)


def video_resolution_options(catalog: Optional[dict] = None) -> list[str]:
    catalog = catalog or get_catalog()
    res = _ordered_unique(
        str(r.get("id", "")).lower() for m in catalog["video"] for k in ("text", "reference")
        for r in (m.get(k) or {}).get("resolutions") or []
    )
    order = ["480p", "720p", "768p", "1080p", "1440p", "1440p-sr", "2k", "4k", "4k-sr"]
    return [AUTO] + sorted(res, key=lambda r: (order.index(r) if r in order else len(order), r))


def video_ratio_options(catalog: Optional[dict] = None) -> list[str]:
    catalog = catalog or get_catalog()
    found = _ordered_unique(
        r.get("id") for m in catalog["video"] for k in ("text", "reference")
        for r in (m.get(k) or {}).get("ratios") or []
    )
    rest = [r for r in found if r not in COMMON_RATIOS]
    return [AUTO] + [r for r in COMMON_RATIOS if r in found] + rest


# -- resolving a widget choice into request fields --------------------------------

def pick_image_size(model: dict, with_reference: bool, ratio: str, tier: str) -> str:
    """Map (aspect ratio, resolution tier) to one of the model's size ids.

    ``auto`` for both keeps the model's default size. Raises ValueError with the
    available choices when the combination does not exist for this model.
    """
    spec = mode_spec(model, with_reference)
    sizes = spec.get("sizes") or []
    if not sizes:
        raise ValueError(f"Vellria: model {model['id']} lists no sizes")
    default_id = spec.get("default_size") or sizes[0]["id"]
    default = next((s for s in sizes if s["id"] == default_id), sizes[0])
    if ratio == AUTO and tier == AUTO:
        return default["id"]
    want_ratio = default.get("ratio") if ratio == AUTO else ratio
    candidates = [s for s in sizes if s.get("ratio") == want_ratio]
    if tier != AUTO:
        candidates = [s for s in candidates if s.get("tier") == tier]
    if not candidates and ratio == AUTO and tier != AUTO:
        candidates = [s for s in sizes if s.get("tier") == tier]
    if not candidates:
        options = ", ".join(sorted({f"{s.get('ratio')} @ {s.get('tier')}" for s in sizes}))
        mode = "with reference images" if with_reference else "without reference images"
        raise ValueError(
            f"Vellria: {model['id']} has no size for aspect ratio '{ratio}' and resolution '{tier}' "
            f"({mode}). Available: {options}"
        )
    for s in candidates:
        if s.get("tier") == default.get("tier"):
            return s["id"]
    return candidates[0]["id"]


def pick_video_resolution(model: dict, with_reference: bool, resolution: str) -> str:
    spec = mode_spec(model, with_reference)
    options = spec.get("resolutions") or []
    if resolution == AUTO:
        return spec.get("default_resolution") or options[0]["id"]
    for r in options:
        if str(r.get("id", "")).lower() == resolution.lower():
            return r["id"]
    raise ValueError(
        f"Vellria: {model['id']} does not offer resolution '{resolution}'. "
        f"Available: {', '.join(r['id'] for r in options)}"
    )


def pick_video_ratio(model: dict, with_reference: bool, ratio: str) -> Optional[str]:
    """Return the ratio to send, or None when the field must be left out."""
    spec = mode_spec(model, with_reference)
    options = spec.get("ratios")
    if not options:
        return None  # model/mode takes no ratio (a start image fixes the frame)
    if ratio == AUTO:
        return spec.get("default_ratio")
    ids = [r["id"] for r in options]
    if ratio not in ids:
        raise ValueError(f"Vellria: {model['id']} does not offer aspect ratio '{ratio}'. Available: {', '.join(ids)}")
    return ratio


def check_video_duration(model: dict, with_reference: bool, duration: int) -> int:
    spec = mode_spec(model, with_reference)
    allowed = spec.get("durations")
    if allowed:
        if duration not in allowed:
            raise ValueError(
                f"Vellria: {model['id']} accepts durations {', '.join(map(str, allowed))} s, got {duration}"
            )
        return duration
    lo, hi = spec.get("min_duration"), spec.get("max_duration")
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and not lo <= duration <= hi:
        raise ValueError(f"Vellria: {model['id']} accepts {lo}-{hi} s, got {duration}")
    return duration
