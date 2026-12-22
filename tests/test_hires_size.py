"""Hi-Res Size gives the hi-res pass its size and keyframes. It replaces Canvas & Timing's hires_ outputs, which rerendered
pass 1 on every change, so both have to agree, and the examples must not go back to the old outputs."""

import json
import pathlib

import pytest
import torch

from minimax_h3_pro import nodes

EXAMPLES = sorted((pathlib.Path(__file__).resolve().parents[1] / "example_workflows").glob("*.json"))
FRAME, LAST = torch.zeros(1, 893, 1092, 3), torch.ones(1, 893, 1092, 3)


@pytest.fixture
def outputs(monkeypatch):
    """A node's outputs, with each fitted image as (image, width, height, fit)."""
    monkeypatch.setattr(nodes, "fit_image", lambda image, *size: (image, *size))

    def run(node, *args, **kwargs):
        nodes.io.NodeOutput.reset_mock()
        node.execute(*args, **kwargs)
        return nodes.io.NodeOutput.call_args.args
    return run


@pytest.mark.parametrize("scale", [1.0, 1.25, 1.5, 2.5])
@pytest.mark.parametrize("fit", nodes.FITS)
def test_matches_the_older_canvas_outputs(outputs, scale, fit):
    canvas = outputs(nodes.H3ProCanvas, "768p (native, best)", 5.0, fit, "16:9", scale, FRAME, LAST)
    size = outputs(nodes.H3ProHiResSize, canvas[2], canvas[3], scale, fit, FRAME, LAST)
    assert size == canvas[6:]


def test_size_without_frames(outputs):
    assert outputs(nodes.H3ProHiResSize, 1344, 768, 1.5) == (2016, 1152, None, None)
    assert all(side % 32 == 0 for side in nodes.hires_size(1344, 768, 1.55))


@pytest.mark.parametrize("frame, scale, warns", [
    (torch.zeros(1, 768, 1344, 3), 1.5, True),   # Canvas & Timing's fitted frame instead of the photo
    (torch.zeros(1, 2000, 3000, 3), 1.5, False),
    (torch.zeros(1, 768, 1344, 3), 1.0, False),  # the hi-res size is the canvas
])
def test_says_when_a_frame_has_no_detail_to_add(outputs, frame, scale, warns):
    nodes.ui.PreviewText.reset_mock()
    outputs(nodes.H3ProHiResSize, 1344, 768, scale, first_frame=frame)
    report = nodes.ui.PreviewText.call_args.args[0]
    assert ("- first_frame is only canvas-sized" in report) is warns


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem[:2])
def test_examples_size_the_hires_pass_on_its_own_node(path):
    workflow = json.loads(path.read_text(encoding="utf-8"))
    by_type = {}
    for node in workflow["nodes"]:
        by_type.setdefault(node["type"], []).append(node)
    for canvas in by_type.get("MiniMaxH3ProCanvas", []):
        assert not [o["name"] for o in canvas["outputs"] if o["name"].startswith("hires_") and o["links"]]
    if "MiniMaxH3ProHiResPass" in by_type:
        (size,), links = by_type["MiniMaxH3ProHiResSize"], {link[0]: link for link in workflow["links"]}
        for upscaler in by_type["MiniMaxH3LatentUpscaleWithModel"]:
            wired = {i["name"]: links[i["link"]][1:3] for i in upscaler["inputs"] if i["name"] in ("width", "height")}
            assert wired == {"width": [size["id"], 0], "height": [size["id"], 1]}
        # the frames come from the original images, never from Canvas & Timing's fitted copies
        canvases = {n["id"] for n in by_type["MiniMaxH3ProCanvas"]}
        assert not [i["name"] for i in size["inputs"] if i["name"].endswith("_frame") and i["link"]
                    and links[i["link"]][1] in canvases]
