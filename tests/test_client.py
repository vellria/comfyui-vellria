import json

import pytest
import requests
import responses

from conftest import BASE, KEY
from vellria_comfy.client import (
    VellriaAPIError,
    VellriaClient,
    VellriaGenerationFailed,
    VellriaTimeout,
)

GEN = f"{BASE}/v1/generations/gen_1"


def err(code, message="msg"):
    return {"error": {"message": message, "type": "invalid_request_error", "param": None, "code": code}}


@pytest.fixture
def client():
    return VellriaClient(KEY, BASE)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


# -- error mapping -----------------------------------------------------------------

@responses.activate
@pytest.mark.parametrize("status,body,headers,expect", [
    (401, err("authentication_required"), {}, ["API key was rejected", "/panel/api-keys"]),
    (402, err("insufficient_balance", "Insufficient credits. Need 10, have 2"), {}, ["not enough credits", "Need 10, have 2", "/panel/billing"]),
    (400, err("invalid_size", "Unknown size"), {}, ["HTTP 400", "invalid_size", "Unknown size"]),
    (400, err("content_blocked"), {}, ["content policy", "No credits were charged"]),
    (429, err("rate_limit_exceeded", "Rate limit: 10 images per minute"), {"Retry-After": "60"}, ["rate limited", "Retry after 60 s"]),
    (403, err("account_suspended", "Account suspended"), {}, ["account_suspended"]),
    (503, err("not_configured"), {}, ["server error", "HTTP 503"]),
    (500, "plain text", {}, ["HTTP 500"]),
])
def test_error_mapping(client, status, body, headers, expect):
    kwargs = {"json": body} if isinstance(body, dict) else {"body": body}
    responses.post(f"{BASE}/v1/generate/image", status=status, headers=headers, **kwargs)
    with pytest.raises(VellriaAPIError) as exc:
        client.generate("image", {"prompt": "x"})
    msg = str(exc.value)
    for part in expect:
        assert part in msg
    assert KEY not in msg
    assert exc.value.status == status


@responses.activate
def test_network_error_is_wrapped_without_key(client):
    responses.post(f"{BASE}/v1/generate/image", body=requests.ConnectionError("boom"))
    with pytest.raises(VellriaAPIError) as exc:
        client.generate("image", {"prompt": "x"})
    assert exc.value.status is None
    assert "could not reach" in str(exc.value)
    assert KEY not in str(exc.value)
    assert KEY not in repr(client)


# -- auth header -------------------------------------------------------------------

@responses.activate
def test_key_only_sent_to_api_origin(client):
    responses.get(f"{BASE}/v1/generations/gen_1/file", body=b"own")
    responses.get("https://cdn.elsewhere.test/out.png", body=b"other")
    assert client.download("/v1/generations/gen_1/file") == b"own"
    assert client.download("https://cdn.elsewhere.test/out.png") == b"other"
    assert responses.calls[0].request.headers["Authorization"] == f"Bearer {KEY}"
    assert "Authorization" not in responses.calls[1].request.headers


# -- upload ------------------------------------------------------------------------

@responses.activate
def test_upload_sends_raw_bytes(client):
    responses.post(f"{BASE}/v1/uploads", status=201, json={
        "id": "up_abc", "url": f"{BASE}/v1/uploads/up_abc", "content_type": "image/png", "bytes": 4, "expires_at": 1,
    })
    out = client.upload_image(b"\x89PNG", "image/png")
    req = responses.calls[0].request
    assert req.body == b"\x89PNG"
    assert req.headers["Content-Type"] == "image/png"
    assert req.headers["Authorization"] == f"Bearer {KEY}"
    assert out["url"] == f"{BASE}/v1/uploads/up_abc"


@responses.activate
def test_upload_415(client):
    responses.post(f"{BASE}/v1/uploads", status=415, json=err("unsupported_media_type", "Unsupported content type"))
    with pytest.raises(VellriaAPIError, match="unsupported_media_type"):
        client.upload_image(b"x", "image/tiff")


@responses.activate
def test_generate_posts_json(client):
    responses.post(f"{BASE}/v1/generate/video", status=202, json={"id": "gen_1", "status": "queued"})
    out = client.generate("video", {"prompt": "p", "model": "m", "duration": 5})
    assert out["id"] == "gen_1"
    assert json.loads(responses.calls[0].request.body) == {"prompt": "p", "model": "m", "duration": 5}


# -- polling -----------------------------------------------------------------------

@responses.activate
def test_poll_until_completed(client):
    responses.get(GEN, json={"id": "gen_1", "status": "queued"})
    responses.get(GEN, json={"id": "gen_1", "status": "processing"})
    responses.get(GEN, json={"id": "gen_1", "status": "completed", "output_url": f"{GEN}/file"})
    clock = FakeClock()
    seen = []
    row = client.wait_for_generation("gen_1", 300, on_status=lambda s, t: seen.append(s),
                                     sleep=clock.sleep, clock=clock)
    assert row["output_url"].endswith("/file")
    assert seen == ["queued", "processing", "completed"]
    # 2 s then 2.5 s (x1.25 backoff)
    assert clock.t == pytest.approx(4.5)


@responses.activate
def test_poll_failed_says_refund(client):
    responses.get(GEN, json={"id": "gen_1", "status": "failed", "error_code": "content_blocked"})
    with pytest.raises(VellriaGenerationFailed) as exc:
        client.wait_for_generation("gen_1", 300, sleep=lambda s: None)
    assert exc.value.error_code == "content_blocked"
    assert "refunded" in str(exc.value)


@responses.activate
def test_poll_timeout(client):
    responses.get(GEN, json={"id": "gen_1", "status": "processing"})
    clock = FakeClock()
    with pytest.raises(VellriaTimeout) as exc:
        client.wait_for_generation("gen_1", 30, sleep=clock.sleep, clock=clock)
    assert exc.value.status == "processing"
    assert clock.t == pytest.approx(30)
    assert "keeps running" in str(exc.value)


@responses.activate
def test_poll_backoff_caps_at_8s(client):
    responses.get(GEN, json={"id": "gen_1", "status": "processing"})
    clock = FakeClock()
    waits = []
    with pytest.raises(VellriaTimeout):
        client.wait_for_generation("gen_1", 60, on_status=lambda s, t: waits.append(t),
                                   sleep=clock.sleep, clock=clock)
    gaps = [b - a for a, b in zip(waits, waits[1:])]
    assert max(gaps) == pytest.approx(8.0)


@responses.activate
def test_poll_interrupt_stops(client):
    responses.get(GEN, json={"id": "gen_1", "status": "processing"})
    calls = {"n": 0}

    class Interrupted(Exception):
        pass

    def check():
        calls["n"] += 1
        if calls["n"] > 3:
            raise Interrupted()

    with pytest.raises(Interrupted):
        client.wait_for_generation("gen_1", 300, check_interrupted=check, sleep=lambda s: None)
    assert len(responses.calls) == 1  # stopped during the first wait


@responses.activate
def test_poll_survives_transient_errors(client):
    responses.get(GEN, status=502, json=err("bad_gateway"))
    responses.get(GEN, body=requests.ConnectionError("blip"))
    responses.get(GEN, json={"id": "gen_1", "status": "completed", "output_url": "/x"})
    row = client.wait_for_generation("gen_1", 300, sleep=lambda s: None)
    assert row["status"] == "completed"


@responses.activate
def test_poll_gives_up_after_repeated_errors(client):
    responses.get(GEN, status=500, json=err("server_error"))
    with pytest.raises(VellriaAPIError):
        client.wait_for_generation("gen_1", 300, sleep=lambda s: None)
    assert len(responses.calls) == 5


@responses.activate
def test_poll_404_is_not_retried(client):
    responses.get(GEN, status=404, json=err("not_found", "Not found"))
    with pytest.raises(VellriaAPIError, match="not_found"):
        client.wait_for_generation("gen_1", 300, sleep=lambda s: None)
    assert len(responses.calls) == 1
