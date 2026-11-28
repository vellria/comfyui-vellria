import json
from pathlib import Path

import pytest

from vellria_comfy import catalog as cat

WORKFLOWS = sorted((Path(__file__).resolve().parent.parent / "example_workflows").glob("*.json"))


def test_there_are_image_and_video_examples():
    names = [p.name for p in WORKFLOWS]
    assert any("image" in n and "video" not in n for n in names)
    assert any("video" in n for n in names)


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_workflow_is_consistent(path, snapshot):
    data = json.loads(path.read_text())
    assert data["version"] == 0.4
    ids = {n["id"] for n in data["nodes"]}
    for link_id, src, src_slot, dst, dst_slot, typ in data["links"]:
        assert src in ids and dst in ids
        dst_node = next(n for n in data["nodes"] if n["id"] == dst)
        assert dst_node["inputs"][dst_slot]["link"] == link_id
        assert dst_node["inputs"][dst_slot]["type"] == typ
    for n in data["nodes"]:
        w = n["widgets_values"]
        if n["type"] == "VellriaImage":
            prompt, model_id, ratio, tier, seed, _control, negative = w
            model = cat.find_model("image", model_id, snapshot)
            assert model is not None
            refs = any(i["link"] for i in n["inputs"] if i["name"].startswith("reference_images"))
            cat.pick_image_size(model, refs, ratio, tier)
        if n["type"] == "VellriaVideo":
            prompt, model_id, duration, resolution, ratio, audio, negative = w
            model = cat.find_model("video", model_id, snapshot)
            assert model is not None
            start = any(i["link"] for i in n["inputs"] if i["name"] == "start_image")
            cat.check_video_duration(model, start, duration)
            cat.pick_video_resolution(model, start, resolution)
            cat.pick_video_ratio(model, start, ratio)
