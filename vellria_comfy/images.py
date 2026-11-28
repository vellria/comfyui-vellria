"""Conversions between ComfyUI IMAGE tensors and image bytes.

ComfyUI IMAGE: ``torch.float32`` tensor, shape ``[batch, height, width, channels]``
(BHWC), values in 0..1, 3 channels.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps


def bytes_to_array(data: bytes) -> np.ndarray:
    """Decode image bytes to a float32 HWC array (RGB, 0..1)."""
    with Image.open(io.BytesIO(data)) as img:
        img = ImageOps.exif_transpose(img)
        rgb = img.convert("RGB")
        return np.asarray(rgb, dtype=np.float32) / 255.0


def bytes_to_tensor(data: bytes):
    """Decode image bytes to a ComfyUI IMAGE tensor of shape [1, H, W, 3]."""
    import torch

    return torch.from_numpy(bytes_to_array(data))[None, ...]


def frame_to_png(frame) -> bytes:
    """Encode one HWC frame (torch tensor or numpy, 0..1) as PNG bytes."""
    if hasattr(frame, "detach"):
        frame = frame.detach().cpu().numpy()
    arr = np.clip(np.asarray(frame, dtype=np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]  # the API rejects transparent references
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    return buf.getvalue()


def image_batch_to_pngs(images) -> list[bytes]:
    """Split a BHWC batch (or a single HWC frame) into PNG byte strings."""
    if images is None:
        return []
    shape = tuple(images.shape)
    if len(shape) == 3:
        return [frame_to_png(images)]
    return [frame_to_png(images[i]) for i in range(shape[0])]
