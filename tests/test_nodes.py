import io
import json

import pytest
import responses
from PIL import Image

from conftest import BASE, FIXED_DURATION_VIDEO, IMAGE_MODEL, KEY, PLAIN_IMAGE_MODEL, VIDEO_MODEL
from vellria_comfy import nodes
from vellria_comfy.config import MissingAPIKey


def png_bytes(w=8, h=6, color=(255, 0, 0)):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


# -- body shapes -------------------------------------------------------------------

def test_image_body_text_mode():
    body = nodes.build_image_body(IMAGE_MODEL, "a cat", "16:9", "2K", 42, "blurry")
    assert body == {"prompt": "a cat", "model": "vellria-test-image", "size": "2560*1440",
                    "seed": 42, "negative_prompt": "blurry"}


def test_image_body_reference_mode():
    urls = [f"{BASE}/v1/uploads/up_1", f"{BASE}/v1/uploads/up_2"]
    body = nodes.build_image_body(IMAGE_MODEL, "edit", "auto", "auto", 7, "", urls)
    assert body == {"prompt": "edit", "model": "vellria-test-image", "size": "1024*1024",
                    "seed": 7, "image_urls": urls}


def test_image_body_omits_undeclared_params():
    body = nodes.build_image_body(PLAIN_IMAGE_MODEL, "x", "auto", "auto", 123)
    assert body == {"prompt": "x", "model": "vellria-plain", "size": "2K"}


def test_negative_prompt_rejected_when_not_declared():
    with pytest.raises(ValueError, match="negative prompt"):
        nodes.build_image_body(PLAIN_IMAGE_MODEL, "x", "auto", "auto", 0, "ugly")
    with pytest.raises(ValueError, match="longer than 50"):
        nodes.build_image_body(IMAGE_MODEL, "x", "auto", "auto", 0, "n" * 51)


def test_reference_bounds():
    nodes._reference_bounds(IMAGE_MODEL, 0)
    nodes._reference_bounds(IMAGE_MODEL, 3)
    with pytest.raises(ValueError, match="1-3"):
        nodes._reference_bounds(IMAGE_MODEL, 4)
    with pytest.raises(ValueError, match="does not accept"):
        nodes._reference_bounds(PLAIN_IMAGE_MODEL, 1)


def test_video_body_text_mode():
    body = nodes.build_video_body(VIDEO_MODEL, "waves", 5, "1080p", "16:9", audio=False)
    assert body == {"prompt": "waves", "model": "vellria-test-video", "duration": 5,
                    "resolution": "1080P", "ratio": "16:9", "audio": False}


def test_video_body_start_image_drops_ratio():
    url = f"{BASE}/v1/uploads/up_1"
    body = nodes.build_video_body(VIDEO_MODEL, "waves", 5, "auto", "16:9", True, "", [url])
    assert body == {"prompt": "waves", "model": "vellria-test-video", "duration": 5,
                    "resolution": "480p", "audio": True, "image_urls": [url]}


def test_video_body_no_audio_param_when_undeclared():
    body = nodes.build_video_body(FIXED_DURATION_VIDEO, "x", 8, "auto", "auto")
    assert "audio" not in body
    assert body["ratio"] == "adaptive"
    with pytest.raises(ValueError):
        nodes.build_video_body(FIXED_DURATION_VIDEO, "x", 5, "auto", "auto")


def test_node_input_types_from_catalog(test_catalog):
    image = nodes.VellriaImage.INPUT_TYPES()
    assert image["required"]["model"][0] == ["vellria-test-image", "vellria-plain"]
    assert "auth" in image["optional"] and "reference_images" in image["optional"]
    video = nodes.VellriaVideo.INPUT_TYPES()
    assert video["required"]["model"][0] == ["vellria-test-video", "vellria-fixed"]
    assert nodes.VellriaVideo.RETURN_TYPES == ("VIDEO", "STRING")
    assert set(nodes.NODE_CLASS_MAPPINGS) == {"VellriaAPIKey", "VellriaImage", "VellriaVideo"}
    for cls in nodes.NODE_CLASS_MAPPINGS.values():
        assert cls.CATEGORY == "Vellria"


def test_api_key_node_output():
    assert nodes.VellriaAPIKey().run("  vll_x  ") == ({"api_key": "vll_x"},)


def test_missing_key_fails_before_network(test_catalog, monkeypatch, tmp_path):
    monkeypatch.delenv("VELLRIA_API_KEY", raising=False)
    monkeypatch.setattr("vellria_comfy.config.CONFIG_PATH", tmp_path / "none.json")
    with responses.RequestsMock() as rsps:  # any request would fail the test
        with pytest.raises(MissingAPIKey):
            nodes.VellriaImage().generate("x", "vellria-plain", "auto", "auto", 0)
        assert len(rsps.calls) == 0


def test_empty_prompt_rejected(test_catalog):
    with pytest.raises(ValueError, match="prompt is empty"):
        nodes.VellriaImage().generate("   ", "vellria-plain", "auto", "auto", 0)


# -- end to end with mocked HTTP ---------------------------------------------------------

def _mock_poll(gen_id, file_body, content_type="image/png"):
    url = f"{BASE}/v1/generations/{gen_id}"
    responses.get(url, json={"id": gen_id, "status": "processing"})
    responses.get(url, json={"id": gen_id, "status": "completed", "output_url": f"{url}/file"})
    responses.get(f"{url}/file", body=file_body, content_type=content_type)


@responses.activate
def test_image_node_end_to_end(test_catalog, env_key, no_sleep):
    torch = pytest.importorskip("torch")
    responses.post(f"{BASE}/v1/uploads", status=201,
                   json={"id": "up_1", "url": f"{BASE}/v1/uploads/up_1", "content_type": "image/png", "bytes": 1, "expires_at": 0})
    responses.post(f"{BASE}/v1/generate/image", status=202,
                   json={"id": "gen_img", "status": "queued", "model": "vellria-test-image", "cost_cents": 5})
    _mock_poll("gen_img", png_bytes(10, 4))

    refs = torch.rand(1, 16, 16, 3)
    (out,) = nodes.VellriaImage().generate("a red box", "vellria-test-image", "auto", "auto", 9,
                                           reference_images=refs)
    assert tuple(out.shape) == (1, 4, 10, 3)
    assert out.dtype == torch.float32
    assert float(out.max()) <= 1.0 and float(out[0, 0, 0, 0]) == pytest.approx(1.0)

    upload, generate = responses.calls[0].request, responses.calls[1].request
    assert upload.headers["Content-Type"] == "image/png" and upload.body[:4] == b"\x89PNG"
    assert json.loads(generate.body) == {"prompt": "a red box", "model": "vellria-test-image",
                                         "size": "1024*1024", "seed": 9,
                                         "image_urls": [f"{BASE}/v1/uploads/up_1"]}
    assert all(c.request.headers["Authorization"] == f"Bearer {KEY}" for c in responses.calls)


@responses.activate
def test_image_node_too_many_refs_uploads_nothing(test_catalog, env_key):
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="1-3"):
        nodes.VellriaImage().generate("x", "vellria-test-image", "auto", "auto", 0,
                                      reference_images=torch.rand(4, 8, 8, 3))
    assert len(responses.calls) == 0


@responses.activate
def test_video_node_end_to_end(test_catalog, env_key, no_sleep, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(nodes, "output_directory", lambda: str(tmp_path))
    monkeypatch.setattr(nodes, "video_from_file", lambda p: ("VIDEO", p))
    responses.post(f"{BASE}/v1/uploads", status=201,
                   json={"id": "up_9", "url": f"{BASE}/v1/uploads/up_9", "content_type": "image/png", "bytes": 1, "expires_at": 0})
    responses.post(f"{BASE}/v1/generate/video", status=202, json={"id": "gen_vid", "status": "queued"})
    _mock_poll("gen_vid", b"\x00\x00\x00\x18ftypmp42fake", "video/mp4")

    out = nodes.VellriaVideo().generate("waves", "vellria-test-video", 6, "auto", "auto",
                                        start_image=torch.rand(2, 8, 8, 3))
    video, path = out["result"]
    assert out["ui"] == {"images": [{"filename": "vellria_gen_vid.mp4", "subfolder": "vellria", "type": "output"}],
                         "animated": (True,)}
    assert path == str(tmp_path / "vellria" / "vellria_gen_vid.mp4")
    assert open(path, "rb").read().startswith(b"\x00\x00\x00\x18ftyp")
    assert video == ("VIDEO", path)
    body = json.loads(responses.calls[1].request.body)
    assert body == {"prompt": "waves", "model": "vellria-test-video", "duration": 6, "resolution": "480p",
                    "audio": True, "image_urls": [f"{BASE}/v1/uploads/up_9"]}
    assert len([c for c in responses.calls if c.request.url.endswith("/v1/uploads")]) == 1


@responses.activate
def test_video_node_without_video_type(test_catalog, env_key, no_sleep, tmp_path, monkeypatch):
    monkeypatch.setattr(nodes, "output_directory", lambda: str(tmp_path))
    responses.post(f"{BASE}/v1/generate/video", status=202, json={"id": "gen_v2", "status": "queued"})
    _mock_poll("gen_v2", b"data", "video/mp4")
    video, path = nodes.VellriaVideo().generate("x", "vellria-test-video", 5, "auto", "16:9")["result"]
    # outside ComfyUI the VIDEO type is unavailable: path is still returned
    assert video is None
    assert path.endswith("vellria_gen_v2.mp4")
    assert json.loads(responses.calls[0].request.body)["ratio"] == "16:9"


@responses.activate
def test_failed_generation_surfaces(test_catalog, env_key, no_sleep):
    responses.post(f"{BASE}/v1/generate/image", status=202, json={"id": "gen_f", "status": "queued"})
    responses.get(f"{BASE}/v1/generations/gen_f", json={"id": "gen_f", "status": "failed", "error_code": "provider_error"})
    from vellria_comfy.client import VellriaGenerationFailed

    with pytest.raises(VellriaGenerationFailed, match="refunded"):
        nodes.VellriaImage().generate("x", "vellria-plain", "auto", "auto", 0)


@responses.activate
def test_insufficient_credits_surfaces(test_catalog, env_key):
    from vellria_comfy.client import VellriaAPIError

    responses.post(f"{BASE}/v1/generate/image", status=402, json={"error": {
        "message": "Insufficient credits. Need 10, have 0", "type": "insufficient_quota",
        "param": None, "code": "insufficient_balance"}})
    with pytest.raises(VellriaAPIError, match="Top up"):
        nodes.VellriaImage().generate("x", "vellria-plain", "auto", "auto", 0)


def test_auth_node_key_used_when_env_missing(test_catalog, monkeypatch, tmp_path):
    monkeypatch.delenv("VELLRIA_API_KEY", raising=False)
    monkeypatch.setattr("vellria_comfy.config.CONFIG_PATH", tmp_path / "none.json")
    client = nodes.make_client({"api_key": "vll_node"})
    assert client.api_key == "vll_node"
