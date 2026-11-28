"""Minimal HTTP client for the Vellria API (https://vellria.com/en/docs).

Endpoints used:

- ``GET  /v1/models``                 public model catalog (no key needed)
- ``POST /v1/uploads``                raw image bytes -> ``{id, url, ...}``
- ``POST /v1/generate/image``         JSON body -> ``202 {id, status, ...}``
- ``POST /v1/generate/video``         JSON body -> ``202 {id, status, ...}``
- ``GET  /v1/generations/{id}``       status: queued | processing | completed | failed
- ``GET  /v1/generations/{id}/file``  the finished file (``output_url``)

Errors share one body shape: ``{"error": {"message", "type", "param", "code"}}``.
The API key is only ever sent in the ``Authorization`` header and only to the
configured API origin; it is never part of an error message.
"""

from __future__ import annotations

import time
from typing import Callable, Optional
from urllib.parse import urljoin, urlparse

import requests

from . import __version__
from .config import API_KEYS_URL, BILLING_URL, DOCS_URL, GALLERY_URL

USER_AGENT = f"vellria-comfyui/{__version__}"

TERMINAL_OK = "completed"
TERMINAL_FAILED = "failed"

# Panel-like polling: start at 2 s, grow 1.25x per round, cap at 8 s.
POLL_INITIAL_S = 2.0
POLL_FACTOR = 1.25
POLL_MAX_S = 8.0
POLL_MAX_CONSECUTIVE_ERRORS = 5

IMAGE_TIMEOUT_S = 5 * 60
VIDEO_TIMEOUT_S = 20 * 60


class VellriaError(RuntimeError):
    """Base error; ``str()`` is a user-facing message."""


class VellriaAPIError(VellriaError):
    def __init__(self, status: Optional[int], code: Optional[str], message: str, retry_after: Optional[str] = None):
        self.status = status
        self.code = code
        self.server_message = message
        self.retry_after = retry_after
        super().__init__(friendly_message(status, code, message, retry_after))


class VellriaGenerationFailed(VellriaError):
    def __init__(self, generation_id: str, error_code: Optional[str]):
        self.generation_id = generation_id
        self.error_code = error_code
        reason = {
            "content_blocked": "the model refused the request (content_blocked)",
            "reference_rejected": "the model could not use the reference image (reference_rejected)",
            "provider_timeout": "the model timed out (provider_timeout)",
        }.get(error_code or "", f"error code: {error_code or 'unknown'}")
        super().__init__(
            f"Vellria: generation {generation_id} failed, {reason}. "
            "Credits for a failed generation are refunded to your balance automatically."
        )


class VellriaTimeout(VellriaError):
    def __init__(self, generation_id: str, status: str, waited_s: float):
        self.generation_id = generation_id
        self.status = status
        super().__init__(
            f"Vellria: generation {generation_id} was still '{status}' after {int(waited_s)} s, "
            "so this node stopped waiting. The job keeps running on the server; if it fails, "
            f"its credits are refunded automatically. A finished result appears at {GALLERY_URL}"
        )


class VellriaInterrupted(VellriaError):
    pass


def friendly_message(status: Optional[int], code: Optional[str], message: str, retry_after: Optional[str] = None) -> str:
    code_txt = f" ({code})" if code else ""
    if status is None:
        return f"Vellria: could not reach the API: {message}"
    if status == 401:
        return (
            f"Vellria: the API key was rejected{code_txt}. Check VELLRIA_API_KEY / config.json, "
            f"or create a new key at {API_KEYS_URL}"
        )
    if status == 402 or code == "insufficient_balance":
        return f"Vellria: not enough credits{code_txt}: {message}. Top up at {BILLING_URL}"
    if status == 403:
        return f"Vellria: request not allowed for this account{code_txt}: {message}"
    if status == 429:
        wait = f" Retry after {retry_after} s." if retry_after else ""
        return f"Vellria: rate limited{code_txt}: {message}.{wait}"
    if code == "content_blocked":
        return f"Vellria: the prompt was refused by the content policy{code_txt}. No credits were charged."
    if status in (400, 404, 409, 413, 415, 422):
        return f"Vellria: request rejected, HTTP {status}{code_txt}: {message}. See {DOCS_URL}"
    if status >= 500:
        return f"Vellria: server error, HTTP {status}{code_txt}: {message}. Try again in a moment."
    return f"Vellria: unexpected response, HTTP {status}{code_txt}: {message}"


def _error_from_response(resp: requests.Response) -> VellriaAPIError:
    code = None
    message = resp.reason or "error"
    try:
        body = resp.json()
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict):
            code = err.get("code") or None
            message = err.get("message") or message
    except ValueError:
        pass
    return VellriaAPIError(resp.status_code, code, str(message), resp.headers.get("Retry-After"))


class VellriaClient:
    def __init__(self, api_key: Optional[str], base_url: str, session: Optional[requests.Session] = None,
                 request_timeout: float = 60.0):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()
        self.request_timeout = request_timeout

    def __repr__(self) -> str:  # never show the key
        return f"VellriaClient(base_url={self.base_url!r})"

    # -- plumbing -----------------------------------------------------------------

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _same_origin(self, url: str) -> bool:
        a, b = urlparse(url), urlparse(self.base_url)
        return (a.scheme, a.netloc.lower()) == (b.scheme, b.netloc.lower())

    def _headers(self, url: str, extra: Optional[dict] = None) -> dict:
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        if self.api_key and self._same_origin(url):
            headers["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            headers.update(extra)
        return headers

    def _request(self, method: str, path_or_url: str, *, timeout: Optional[float] = None, **kwargs) -> requests.Response:
        url = path_or_url if path_or_url.startswith("http") else self._url(path_or_url)
        headers = self._headers(url, kwargs.pop("headers", None))
        try:
            resp = self.session.request(method, url, headers=headers, timeout=timeout or self.request_timeout, **kwargs)
        except requests.RequestException as exc:
            # The exception text can include the URL but never the headers.
            raise VellriaAPIError(None, None, type(exc).__name__ + ": " + str(exc)) from None
        if resp.status_code >= 400:
            raise _error_from_response(resp)
        return resp

    def _json(self, resp: requests.Response) -> dict:
        try:
            data = resp.json()
        except ValueError:
            raise VellriaAPIError(resp.status_code, None, "response was not JSON") from None
        if not isinstance(data, dict):
            raise VellriaAPIError(resp.status_code, None, "unexpected JSON shape")
        return data

    # -- endpoints ----------------------------------------------------------------

    def list_models(self, timeout: float = 5.0) -> dict:
        return self._json(self._request("GET", "/v1/models", timeout=timeout))

    def upload_image(self, data: bytes, content_type: str = "image/png") -> dict:
        """``POST /v1/uploads`` with the raw bytes; returns ``{id, url, ...}``.

        The returned ``url`` goes into ``image_urls`` of a generate request.
        """
        resp = self._request("POST", "/v1/uploads", data=data, headers={"Content-Type": content_type}, timeout=120)
        body = self._json(resp)
        if not isinstance(body.get("url"), str):
            raise VellriaAPIError(resp.status_code, None, "upload response has no url")
        return body

    def generate(self, kind: str, body: dict) -> dict:
        if kind not in ("image", "video"):
            raise ValueError(kind)
        resp = self._request("POST", f"/v1/generate/{kind}", json=body)
        data = self._json(resp)
        if not isinstance(data.get("id"), str):
            raise VellriaAPIError(resp.status_code, None, "generate response has no id")
        return data

    def get_generation(self, generation_id: str) -> dict:
        return self._json(self._request("GET", f"/v1/generations/{generation_id}"))

    def download(self, url: str, timeout: float = 300.0) -> bytes:
        absolute = urljoin(self.base_url + "/", url)
        return self._request("GET", absolute, timeout=timeout, headers={"Accept": "*/*"}).content

    # -- polling ------------------------------------------------------------------

    def wait_for_generation(
        self,
        generation_id: str,
        timeout_s: float,
        check_interrupted: Optional[Callable[[], None]] = None,
        on_status: Optional[Callable[[str, float], None]] = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> dict:
        """Poll until the generation is completed (returns the row) or failed (raises).

        ``check_interrupted`` is called between polls and during waits; it should
        raise to abort (ComfyUI's ``throw_exception_if_processing_interrupted``).
        """
        start = clock()
        interval = POLL_INITIAL_S
        errors = 0
        status = "queued"
        while True:
            if check_interrupted:
                check_interrupted()
            try:
                row = self.get_generation(generation_id)
                errors = 0
            except VellriaAPIError as exc:
                transient = exc.status is None or exc.status >= 500 or exc.status == 429
                errors += 1
                if not transient or errors >= POLL_MAX_CONSECUTIVE_ERRORS:
                    raise
                row = None
            if row is not None:
                status = str(row.get("status") or "")
                if on_status:
                    on_status(status, clock() - start)
                if status == TERMINAL_OK:
                    if not row.get("output_url"):
                        raise VellriaError(
                            f"Vellria: generation {generation_id} completed but has no file "
                            "(it may have expired or been deleted)."
                        )
                    return row
                if status == TERMINAL_FAILED:
                    raise VellriaGenerationFailed(generation_id, row.get("error_code"))
            elapsed = clock() - start
            if elapsed >= timeout_s:
                raise VellriaTimeout(generation_id, status, elapsed)
            wait = min(interval, max(0.0, timeout_s - elapsed))
            _interruptible_sleep(wait, sleep, check_interrupted)
            interval = min(interval * POLL_FACTOR, POLL_MAX_S)


def _interruptible_sleep(seconds: float, sleep: Callable[[float], None], check: Optional[Callable[[], None]]) -> None:
    step = 0.25
    remaining = seconds
    while remaining > 0:
        chunk = min(step, remaining)
        sleep(chunk)
        remaining -= chunk
        if check:
            check()
