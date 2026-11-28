"""ComfyUI entry point for the Vellria nodes.

At import the model list is fetched from GET /v1/models (timeout 5 s). If that
fails, a cached or bundled list is used; startup never fails on network errors.
"""

import logging

if __package__:  # loaded by ComfyUI as a package
    from .vellria_comfy import catalog as _catalog
    from .vellria_comfy.client import VellriaClient as _Client
    from .vellria_comfy.config import resolve_base_url as _base_url
    from .vellria_comfy.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

    try:
        # The catalog is public: no API key is sent at startup.
        _catalog.init_catalog(_Client(None, _base_url()), timeout=5.0)
    except Exception as exc:  # never break ComfyUI startup
        logging.getLogger("vellria").warning("Vellria: model list init failed: %s", exc)
        _catalog.init_catalog(None)
else:  # imported as a plain module (e.g. by pytest collecting the repo root)
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
