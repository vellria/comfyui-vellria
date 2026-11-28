"""ComfyUI nodes: Vellria API Key, Vellria Image, Vellria Video.

Written against the classic custom-node interface (INPUT_TYPES / RETURN_TYPES /
FUNCTION), which current ComfyUI still loads, so the package also works on
older installs. ComfyUI-only imports are guarded so the module imports (and is
testable) without ComfyUI.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Callable, Optional

from . import catalog as cat
from .client import IMAGE_TIMEOUT_S, VIDEO_TIMEOUT_S, VellriaClient
from .config import resolve_api_key, resolve_base_url
from .images import bytes_to_tensor, image_batch_to_pngs

log = logging.getLogger("vellria")

CATEGORY = "Vellria"
AUTH_TYPE = "VELLRIA_AUTH"
SEED_MAX = 2147483647


# -- ComfyUI hooks (guarded) -------------------------------------------------------

def interrupt_checker() -> Optional[Callable[[], None]]:
    """ComfyUI's cancel hook, or None outside ComfyUI."""
    try:
        import comfy.model_management as mm  # type: ignore

        return mm.throw_exception_if_processing_interrupted
    except Exception:
        return None


def output_directory() -> str:
    try:
        import folder_paths  # type: ignore

        return folder_paths.get_output_directory()
    except Exception:
        return os.path.join(os.getcwd(), "output")


def video_from_file(path: str):
    """Wrap a file in ComfyUI's VIDEO type, or return None on ComfyUI builds without it.

    Current ComfyUI exposes it as ``comfy_api.latest.InputImpl.VideoFromFile``;
    earlier builds as ``comfy_api.input_impl.VideoFromFile``.
    """
    try:
        from comfy_api.latest import InputImpl  # type: ignore

        return InputImpl.VideoFromFile(path)
    except Exception:
        pass
    try:
        from comfy_api.input_impl import VideoFromFile  # type: ignore

        return VideoFromFile(path)
    except Exception:
        log.warning("Vellria: this ComfyUI has no VIDEO type; returning only the file path")
        return None


def make_client(auth: Optional[dict]) -> VellriaClient:
    node_key = auth.get("api_key") if isinstance(auth, dict) else None
    return VellriaClient(resolve_api_key(node_key), resolve_base_url())


# -- request bodies (pure; unit tested) ---------------------------------------------

def _reference_bounds(model: dict, count: int) -> None:
    spec = cat.mode_spec(model, count > 0)
    refs = spec.get("reference_images")
    if count == 0:
        if refs and refs.get("min", 0) > 0:
            raise ValueError(f"Vellria: {model['id']} needs at least {refs['min']} reference image(s)")
        return
    if not refs:
        raise ValueError(f"Vellria: {model['id']} does not accept reference images")
    if not refs.get("min", 0) <= count <= refs.get("max", 0):
        raise ValueError(
            f"Vellria: {model['id']} accepts {refs.get('min', 0)}-{refs.get('max', 0)} reference images, got {count}"
        )


def _apply_negative(body: dict, spec: dict, model_id: str, negative_prompt: str) -> None:
    negative = (negative_prompt or "").strip()
    if not negative:
        return
    param = cat.declared_params(spec).get("negative_prompt")
    if not param:
        raise ValueError(f"Vellria: {model_id} does not take a negative prompt; clear the negative_prompt field")
    limit = param.get("max_length")
    if isinstance(limit, int) and len(negative) > limit:
        raise ValueError(f"Vellria: negative_prompt is longer than {limit} characters")
    body["negative_prompt"] = negative


def build_image_body(model: dict, prompt: str, aspect_ratio: str, resolution: str, seed: int,
                     negative_prompt: str = "", image_urls: Optional[list] = None) -> dict:
    urls = list(image_urls or [])
    with_ref = bool(urls)
    spec = cat.mode_spec(model, with_ref)
    body = {
        "prompt": prompt,
        "model": model["id"],
        "size": cat.pick_image_size(model, with_ref, aspect_ratio, resolution),
    }
    seed_param = cat.declared_params(spec).get("seed")
    if seed_param is not None:
        lo, hi = seed_param.get("min", 0), seed_param.get("max", SEED_MAX)
        body["seed"] = max(lo, min(int(seed), hi))
    _apply_negative(body, spec, model["id"], negative_prompt)
    if urls:
        body["image_urls"] = urls
    return body


def build_video_body(model: dict, prompt: str, duration: int, resolution: str, aspect_ratio: str,
                     audio: bool = True, negative_prompt: str = "", image_urls: Optional[list] = None) -> dict:
    urls = list(image_urls or [])
    with_ref = bool(urls)
    spec = cat.mode_spec(model, with_ref)
    body = {
        "prompt": prompt,
        "model": model["id"],
        "duration": cat.check_video_duration(model, with_ref, int(duration)),
        "resolution": cat.pick_video_resolution(model, with_ref, resolution),
    }
    ratio = cat.pick_video_ratio(model, with_ref, aspect_ratio)
    if ratio:
        body["ratio"] = ratio
    if "audio" in cat.declared_params(spec):
        body["audio"] = bool(audio)
    _apply_negative(body, spec, model["id"], negative_prompt)
    if urls:
        body["image_urls"] = urls  # frame mode (default): the image is the first frame
    return body


def _require_model(kind: str, model_id: str) -> dict:
    model = cat.find_model(kind, model_id)
    if model is None:
        raise ValueError(f"Vellria: unknown {kind} model '{model_id}'. Restart ComfyUI to refresh the model list.")
    return model


def _require_prompt(prompt: str) -> str:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Vellria: prompt is empty")
    return prompt


def _upload_all(client: VellriaClient, pngs: list) -> list:
    return [client.upload_image(png, "image/png")["url"] for png in pngs]


def _log_status(kind: str, generation_id: str):
    last = {"status": None}

    def on_status(status: str, elapsed: float) -> None:
        if status != last["status"]:
            last["status"] = status
            log.info("Vellria %s %s: %s (%.0f s)", kind, generation_id, status, elapsed)

    return on_status


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", value)[:80]


# -- nodes ----------------------------------------------------------------------------

class VellriaAPIKey:
    """Optional. Supplies a key when neither VELLRIA_API_KEY nor config.json is set.

    The widget value is saved inside the workflow JSON; prefer the env variable.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "vll_... key. Saved into the workflow file! Prefer the VELLRIA_API_KEY "
                               "environment variable or config.json; those take precedence over this field.",
                }),
            }
        }

    RETURN_TYPES = (AUTH_TYPE,)
    RETURN_NAMES = ("auth",)
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "Vellria API key (optional; VELLRIA_API_KEY env and config.json win over this field)."

    def run(self, api_key: str):
        return ({"api_key": (api_key or "").strip()},)


class VellriaImage:
    @classmethod
    def INPUT_TYPES(cls):
        models = cat.model_ids("image")
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": (models, {"default": models[0]} if models else {}),
                "aspect_ratio": (cat.image_ratio_options(), {"default": cat.AUTO,
                                 "tooltip": "auto = the model's default size"}),
                "resolution": (cat.image_tier_options(), {"default": cat.AUTO,
                               "tooltip": "Resolution tier; auto picks the model's default tier"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": SEED_MAX, "control_after_generate": True,
                         "tooltip": "Sent only to models that accept a seed"}),
            },
            "optional": {
                "negative_prompt": ("STRING", {"multiline": True, "default": "",
                                    "tooltip": "Only for models that accept one; leave empty otherwise"}),
                "reference_images": ("IMAGE", {"tooltip": "Each frame of the batch is one reference image"}),
                "reference_images_2": ("IMAGE",),
                "reference_images_3": ("IMAGE",),
                "auth": (AUTH_TYPE,),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "generate"
    CATEGORY = CATEGORY
    DESCRIPTION = "Generate an image with the Vellria API. Uses credits from your Vellria balance."

    def generate(self, prompt, model, aspect_ratio, resolution, seed, negative_prompt="",
                 reference_images=None, reference_images_2=None, reference_images_3=None, auth=None):
        prompt = _require_prompt(prompt)
        spec_model = _require_model("image", model)
        pngs = []
        for batch in (reference_images, reference_images_2, reference_images_3):
            pngs.extend(image_batch_to_pngs(batch))
        _reference_bounds(spec_model, len(pngs))
        # Validate everything that can be checked locally before any upload.
        build_image_body(spec_model, prompt, aspect_ratio, resolution, seed, negative_prompt,
                         ["https://placeholder"] * len(pngs))

        client = make_client(auth)
        check = interrupt_checker()
        urls = _upload_all(client, pngs)
        if check:
            check()  # cancelled while uploading: stop before anything is charged
        body = build_image_body(spec_model, prompt, aspect_ratio, resolution, seed, negative_prompt, urls)
        started = client.generate("image", body)
        gen_id = started["id"]
        log.info("Vellria image %s started (%s credits)", gen_id, started.get("cost_cents"))
        row = client.wait_for_generation(gen_id, IMAGE_TIMEOUT_S, check, _log_status("image", gen_id))
        data = client.download(row["output_url"])
        return (bytes_to_tensor(data),)


class VellriaVideo:
    @classmethod
    def INPUT_TYPES(cls):
        models = cat.model_ids("video")
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": (models, {"default": models[0]} if models else {}),
                "duration": ("INT", {"default": 5, "min": 1, "max": 30, "step": 1,
                             "tooltip": "Seconds; the allowed range depends on the model"}),
                "resolution": (cat.video_resolution_options(), {"default": cat.AUTO}),
                "aspect_ratio": (cat.video_ratio_options(), {"default": cat.AUTO,
                                 "tooltip": "Ignored with a start image on models whose frame follows the image"}),
                "audio": ("BOOLEAN", {"default": True, "tooltip": "Sent only to models with an audio switch"}),
            },
            "optional": {
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "start_image": ("IMAGE", {"tooltip": "First frame (image to video). Only the first frame of a batch is used."}),
                "auth": (AUTH_TYPE,),
            },
        }

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "file_path")
    FUNCTION = "generate"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True
    DESCRIPTION = "Generate a video with the Vellria API and save it to ComfyUI's output folder. Uses credits."

    def generate(self, prompt, model, duration, resolution, aspect_ratio, audio=True, negative_prompt="",
                 start_image=None, auth=None):
        prompt = _require_prompt(prompt)
        spec_model = _require_model("video", model)
        pngs = image_batch_to_pngs(start_image)[:1]
        _reference_bounds(spec_model, len(pngs))
        build_video_body(spec_model, prompt, duration, resolution, aspect_ratio, audio, negative_prompt,
                         ["https://placeholder"] * len(pngs))

        client = make_client(auth)
        check = interrupt_checker()
        urls = _upload_all(client, pngs)
        if check:
            check()  # cancelled while uploading: stop before anything is charged
        body = build_video_body(spec_model, prompt, duration, resolution, aspect_ratio, audio, negative_prompt, urls)
        started = client.generate("video", body)
        gen_id = started["id"]
        log.info("Vellria video %s started (%s credits)", gen_id, started.get("cost_cents"))
        row = client.wait_for_generation(gen_id, VIDEO_TIMEOUT_S, check, _log_status("video", gen_id))
        data = client.download(row["output_url"], timeout=600)

        out_dir = os.path.join(output_directory(), "vellria")
        os.makedirs(out_dir, exist_ok=True)
        ext = ".webm" if data[:4] == b"\x1a\x45\xdf\xa3" else ".mp4"
        path = os.path.join(out_dir, f"vellria_{_safe_name(gen_id)}{ext}")
        with open(path, "wb") as fh:
            fh.write(data)
        # Same UI payload as core SaveVideo (comfy_api.latest.ui.PreviewVideo): previews the file in the node.
        preview = {"filename": os.path.basename(path), "subfolder": "vellria", "type": "output"}
        return {"ui": {"images": [preview], "animated": (True,)}, "result": (video_from_file(path), path)}


NODE_CLASS_MAPPINGS = {
    "VellriaAPIKey": VellriaAPIKey,
    "VellriaImage": VellriaImage,
    "VellriaVideo": VellriaVideo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VellriaAPIKey": "Vellria API Key",
    "VellriaImage": "Vellria Image",
    "VellriaVideo": "Vellria Video",
}
