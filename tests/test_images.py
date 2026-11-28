import io

import numpy as np
import pytest
from PIL import Image

from vellria_comfy import images


def _png(w, h, mode="RGB", color=(0, 128, 255)):
    buf = io.BytesIO()
    Image.new(mode, (w, h), color if mode == "RGB" else color + (128,)).save(buf, format="PNG")
    return buf.getvalue()


def test_bytes_to_array_shape_and_range():
    arr = images.bytes_to_array(_png(5, 3))
    assert arr.shape == (3, 5, 3)
    assert arr.dtype == np.float32
    assert arr[0, 0].tolist() == pytest.approx([0.0, 128 / 255, 1.0])


def test_rgba_input_is_flattened_to_rgb():
    assert images.bytes_to_array(_png(2, 2, "RGBA")).shape == (2, 2, 3)


def test_bytes_to_tensor_bhwc():
    torch = pytest.importorskip("torch")
    t = images.bytes_to_tensor(_png(7, 4))
    assert tuple(t.shape) == (1, 4, 7, 3)
    assert t.dtype == torch.float32


def test_batch_to_pngs_roundtrip_numpy():
    batch = np.zeros((2, 4, 6, 3), dtype=np.float32)
    batch[1] = 1.0
    pngs = images.image_batch_to_pngs(batch)
    assert len(pngs) == 2
    back = images.bytes_to_array(pngs[1])
    assert back.shape == (4, 6, 3) and back.min() == 1.0


def test_alpha_and_gray_frames_become_rgb():
    rgba = np.ones((3, 3, 4), dtype=np.float32)
    gray = np.ones((3, 3, 1), dtype=np.float32)
    for frame in (rgba, gray):
        with Image.open(io.BytesIO(images.frame_to_png(frame))) as img:
            assert img.mode == "RGB"


def test_none_batch():
    assert images.image_batch_to_pngs(None) == []
