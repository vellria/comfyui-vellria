import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vellria_comfy import catalog as cat  # noqa: E402

BASE = "https://api.test"
KEY = "vll_test_secret_key_1234567890"


@pytest.fixture
def snapshot():
    with open(cat.SNAPSHOT_PATH, encoding="utf-8") as fh:
        return json.load(fh)


SEED_PARAM = {"name": "seed", "type": "integer", "min": 0, "max": 2147483647, "random_when_omitted": True}
NEG_PARAM = {"name": "negative_prompt", "type": "text", "max_length": 50}
REFS = {"min": 0, "max": 3, "extra_credits": 0, "roles": None, "limits": {"max_bytes": 1}}


def _sizes(*items):
    return [{"id": i, "label": i, "credits": 5, "ratio": r, "tier": t} for i, r, t in items]


IMAGE_MODEL = {
    "id": "vellria-test-image",
    "label": "Test Image",
    "kind": "image",
    "text": {
        "sizes": _sizes(("1024*1024", "1:1", "1K"), ("2048*2048", "1:1", "2K"),
                        ("1280*720", "16:9", "1K"), ("2560*1440", "16:9", "2K")),
        "default_size": "1024*1024",
        "max_prompt_length": 1000,
        "parameters": [SEED_PARAM, NEG_PARAM],
        "reference_images": None,
    },
    "reference": {
        "sizes": _sizes(("1024*1024", "1:1", "1K"), ("adaptive-1K", "adaptive", "1K")),
        "default_size": "1024*1024",
        "max_prompt_length": 1000,
        "parameters": [SEED_PARAM],
        "reference_images": dict(REFS, min=1),
    },
}

PLAIN_IMAGE_MODEL = {
    "id": "vellria-plain",
    "label": "Plain",
    "kind": "image",
    "text": {"sizes": _sizes(("2K", "1:1", "2K")), "default_size": "2K", "parameters": [], "reference_images": None},
    "reference": {"sizes": _sizes(("2K", "1:1", "2K")), "default_size": "2K", "parameters": [], "reference_images": None},
}

VIDEO_MODEL = {
    "id": "vellria-test-video",
    "label": "Test Video",
    "kind": "video",
    "text": {
        "resolutions": [{"id": "480p", "label": "480p", "credits_per_second": 10},
                        {"id": "1080P", "label": "1080p", "credits_per_second": 30}],
        "default_resolution": "480p",
        "min_duration": 4,
        "max_duration": 15,
        "ratios": [{"id": "adaptive", "label": "Adaptive"}, {"id": "16:9", "label": "16:9"}],
        "default_ratio": "adaptive",
        "parameters": [{"name": "audio", "type": "boolean", "default": True}],
        "reference_images": None,
    },
    "reference": {
        "resolutions": [{"id": "480p", "label": "480p", "credits_per_second": 10}],
        "default_resolution": "480p",
        "min_duration": 4,
        "max_duration": 15,
        "ratios": None,
        "default_ratio": None,
        "parameters": [{"name": "audio", "type": "boolean", "default": True}],
        "reference_images": {"min": 1, "max": 1, "extra_credits": 0, "roles": None, "limits": {"max_bytes": 1}},
    },
}

FIXED_DURATION_VIDEO = {
    "id": "vellria-fixed",
    "label": "Fixed",
    "kind": "video",
    "text": dict(VIDEO_MODEL["text"], durations=[6, 8, 10], parameters=[]),
    "reference": dict(VIDEO_MODEL["reference"], durations=[6, 8, 10], parameters=[]),
}

TEST_CATALOG = {"image": [IMAGE_MODEL, PLAIN_IMAGE_MODEL], "video": [VIDEO_MODEL, FIXED_DURATION_VIDEO]}


@pytest.fixture
def test_catalog():
    cat.set_catalog(TEST_CATALOG)
    yield TEST_CATALOG
    cat.set_catalog(None, "none")


@pytest.fixture
def env_key(monkeypatch, tmp_path):
    """Key from env, base URL pointed at the mock host, no config file."""
    monkeypatch.setenv("VELLRIA_API_KEY", KEY)
    monkeypatch.setenv("VELLRIA_BASE_URL", BASE)
    monkeypatch.setattr("vellria_comfy.config.CONFIG_PATH", tmp_path / "missing.json")


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr("vellria_comfy.client.time.sleep", lambda s: None)
