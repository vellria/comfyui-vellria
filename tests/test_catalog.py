import json

import pytest
import requests
import responses

from conftest import BASE, IMAGE_MODEL, PLAIN_IMAGE_MODEL, TEST_CATALOG, VIDEO_MODEL, FIXED_DURATION_VIDEO
from vellria_comfy import catalog as cat
from vellria_comfy.client import VellriaClient


@pytest.fixture
def paths(tmp_path):
    snap = tmp_path / "snapshot.json"
    snap.write_text(json.dumps({"image": [PLAIN_IMAGE_MODEL], "video": []}))
    return tmp_path / "cache" / "models.json", snap


@responses.activate
def test_live_catalog_is_used_and_cached(paths):
    cache, snap = paths
    responses.get(f"{BASE}/v1/models", json=dict(TEST_CATALOG, text=[{"id": "chat"}]))
    data, source = cat.load_catalog(VellriaClient(None, BASE), cache_path=cache, snapshot_path=snap)
    assert source == "live"
    assert [m["id"] for m in data["image"]] == ["vellria-test-image", "vellria-plain"]
    assert "text" not in data
    assert json.loads(cache.read_text())["video"][0]["id"] == "vellria-test-video"
    # catalog is public: no key is sent at startup
    assert "Authorization" not in responses.calls[0].request.headers


@responses.activate
def test_offline_falls_back_to_cache(paths):
    cache, snap = paths
    cache.parent.mkdir()
    cache.write_text(json.dumps(TEST_CATALOG))
    responses.get(f"{BASE}/v1/models", body=requests.ConnectionError("offline"))
    data, source = cat.load_catalog(VellriaClient(None, BASE), cache_path=cache, snapshot_path=snap)
    assert source == "cache"
    assert len(data["image"]) == 2


@responses.activate
def test_offline_without_cache_uses_snapshot(paths):
    cache, snap = paths
    responses.get(f"{BASE}/v1/models", status=503, json={"error": {"code": "unavailable", "message": "x"}})
    data, source = cat.load_catalog(VellriaClient(None, BASE), cache_path=cache, snapshot_path=snap)
    assert source == "snapshot"
    assert data["image"][0]["id"] == "vellria-plain"


@responses.activate
def test_bad_shape_falls_back(paths):
    cache, snap = paths
    responses.get(f"{BASE}/v1/models", json={"image": "nope"})
    _, source = cat.load_catalog(VellriaClient(None, BASE), cache_path=cache, snapshot_path=snap)
    assert source == "snapshot"


def test_corrupt_cache_ignored(paths):
    cache, snap = paths
    cache.parent.mkdir()
    cache.write_text("{broken")
    _, source = cat.load_catalog(None, cache_path=cache, snapshot_path=snap)
    assert source == "snapshot"


def test_bundled_snapshot_is_valid(snapshot):
    assert cat._valid(snapshot)
    assert snapshot["image"] and snapshot["video"]
    for m in snapshot["image"]:
        assert m["text"]["default_size"] in [s["id"] for s in m["text"]["sizes"]]
    for m in snapshot["video"]:
        assert m["text"]["default_resolution"] in [r["id"] for r in m["text"]["resolutions"]]


def test_widget_options(test_catalog):
    assert cat.model_ids("image") == ["vellria-test-image", "vellria-plain"]
    assert cat.model_ids("video") == ["vellria-test-video", "vellria-fixed"]
    assert cat.image_ratio_options() == ["auto", "1:1", "16:9", "adaptive"]
    assert cat.image_tier_options() == ["auto", "1K", "2K"]
    assert cat.video_resolution_options() == ["auto", "480p", "1080p"]
    assert cat.video_ratio_options() == ["auto", "16:9", "adaptive"]


@pytest.mark.parametrize("ratio,tier,refs,expected", [
    ("auto", "auto", False, "1024*1024"),
    ("16:9", "auto", False, "1280*720"),
    ("16:9", "2K", False, "2560*1440"),
    ("auto", "2K", False, "2048*2048"),
    ("adaptive", "auto", True, "adaptive-1K"),
])
def test_pick_image_size(ratio, tier, refs, expected):
    assert cat.pick_image_size(IMAGE_MODEL, refs, ratio, tier) == expected


def test_pick_image_size_unavailable_lists_options():
    with pytest.raises(ValueError, match="Available: .*16:9 @ 2K"):
        cat.pick_image_size(IMAGE_MODEL, False, "9:16", "auto")


def test_video_choices():
    assert cat.pick_video_resolution(VIDEO_MODEL, False, "auto") == "480p"
    assert cat.pick_video_resolution(VIDEO_MODEL, False, "1080p") == "1080P"  # case-insensitive
    with pytest.raises(ValueError, match="Available: 480p"):
        cat.pick_video_resolution(VIDEO_MODEL, True, "1080p")
    assert cat.pick_video_ratio(VIDEO_MODEL, False, "auto") == "adaptive"
    assert cat.pick_video_ratio(VIDEO_MODEL, True, "16:9") is None
    with pytest.raises(ValueError):
        cat.pick_video_ratio(VIDEO_MODEL, False, "4:3")
    assert cat.check_video_duration(FIXED_DURATION_VIDEO, False, 8) == 8
    with pytest.raises(ValueError, match="6, 8, 10"):
        cat.check_video_duration(FIXED_DURATION_VIDEO, False, 7)
    with pytest.raises(ValueError, match="4-15"):
        cat.check_video_duration(VIDEO_MODEL, False, 20)
