"""Exercise the shipped examples without credentials, guide downloads or a prompt model."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from minimax_h3_pro import context_ir, example_prompt, nodes

ROOT = Path(__file__).resolve().parents[1]


def workflow(number):
    path = next((ROOT / "examples").glob(number + "_*.json"))
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(params=["01", "03"])
def example(request):
    return request.param


@pytest.fixture
def scene(example, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("The included prompt must not touch a writer, guide or the user's prompt cache")

    for attr in ("_recall", "_remember", "_prompt_key"):
        monkeypatch.setattr(nodes, attr, unexpected)
    for attr in ("_claude", "_local"):
        monkeypatch.setattr(nodes.H3ProContextIR, attr, unexpected)
    monkeypatch.setattr(context_ir, "system_prompt", unexpected)

    graph = {node["type"]: node for node in workflow(example)["nodes"]}
    writer = graph["MiniMaxH3ProContextIR"]
    assert writer["properties"]["h3pro_example"] == example
    assert writer["widgets_values"] == list(writer["widgets_values_named"].values())
    args = dict(writer["widgets_values_named"])
    args.pop("control_after_generate")
    assert args["provider"] == example_prompt.PROVIDER
    if example == "03":
        monkeypatch.setattr(sys.modules["comfy_api.latest"], "InputImpl", SimpleNamespace(VideoFromFile=unexpected))
        return dict(args, first_frame=None, width=1344, height=768, length=124)

    # At this draft size fit_image needs no ComfyUI resizer. Stub only the decoder.
    photo = torch.zeros(1, 480, 608, 3)

    def decode(path):
        assert Path(path) == ROOT / "examples/media" / graph["LoadImage"]["widgets_values_named"]["image"]
        return SimpleNamespace(get_components=lambda: SimpleNamespace(images=photo))

    monkeypatch.setattr(sys.modules["comfy_api.latest"], "InputImpl", SimpleNamespace(VideoFromFile=decode))
    return dict(args, first_frame=photo.clone(), width=608, height=480, length=124)


def run(scene, **overrides):
    nodes.H3ProContextIR.execute(**(scene | overrides))
    return nodes.io.NodeOutput.call_args.args


def test_included_prompt_matches_the_workflow(example, scene):
    assert scene["provider"] not in nodes.PROVIDERS  # Remake shares the two ordinary writers
    assert nodes.H3ProContextIR.check_lazy_status(**scene, llm=None) == []
    prompt, report = run(scene)
    assert "included example prompt" in report
    assert "integrated_multimodal_description:" in prompt
    assert prompt == (ROOT / f"minimax_h3_pro/example_{example}.txt").read_text(encoding="utf-8").strip()
    if example == "01":
        assert prompt in (ROOT / "README.md").read_text(encoding="utf-8")
    else:
        # The original Turbo render and the benchmark use the same knight prompt.
        assert any(prompt in (n.get("widgets_values") or []) for n in workflow("09")["nodes"])
        assert run(scene, width=864, height=480)[0] == prompt
    mode = "i2va" if example == "01" else "t2va"
    assert not context_ir.lint(prompt, mode, 124 / 24, scene["sound"], context_ir.parse_dialogue(scene["dialogue"]))
    assert run(scene, seed=42, claude_model="unused", temperature=0)[0] == prompt


def test_same_prompt_goes_to_preview_and_video(example):
    wf = workflow(example)
    graph = {n["type"]: n for n in wf["nodes"]}
    assert "ComfySwitchNode" not in graph and "PrimitiveStringMultiline" not in graph
    output = graph["MiniMaxH3ProContextIR"]["outputs"][0]
    for node_type, name in (("PreviewAny", "source"), ("MiniMaxH3ProImageToVideo", "prompt")):
        slot = next(i for i in graph[node_type]["inputs"] if i["name"] == name)
        assert slot["link"] in output["links"]
    for favorite in wf["extra"]["favoritedWidgets"]["favorites"]:
        node = next(n for n in wf["nodes"] if str(n["id"]) == favorite["nodeId"])
        assert favorite["widgetName"] in node["widgets_values_named"]


@pytest.mark.parametrize("changes", [
    {"idea": ""}, {"dialogue": ""}, {"sound": "silent"}, {"camera": "static"}, {"motion": "subtle"},
    {"music": "piano"}, {"length": 141}, {"last_frame": torch.zeros(1)},
    {"character_refs": {"picture_2": torch.zeros(1)}}, {"prompt_format": "ref2va"}, {"reference_notes": "Alice"},
])
def test_changed_scene_requires_an_explicit_writer(scene, changes):
    with pytest.raises(ValueError, match="Choose claude or local LLM"):
        run(scene, **changes)


def test_adding_or_removing_a_first_frame_stops_the_run(scene):
    with pytest.raises(ValueError, match="photo"):
        run(scene, first_frame=None if scene["first_frame"] is not None else torch.zeros(1, 64, 64, 3))


@pytest.mark.parametrize("example", ["01"])
def test_changed_pixels_under_the_same_filename_stop_the_run(scene):
    scene["first_frame"][0, 0, 0, 0] = 1
    with pytest.raises(ValueError, match="photo"):
        run(scene)


@pytest.mark.parametrize("example", ["03"])
def test_editing_the_finished_knight_dialogue_skips_the_writer(scene):
    original, _ = run(scene)
    edited = original.replace("Obviously. I am not a barbarian.", "Of course. Make it two.")
    assert edited != original
    prompt, report = run(scene, idea=edited, dialogue="", music="")
    assert prompt == edited
    assert "as written" in report


def test_manual_and_disabled_modes_never_use_the_example_text(scene):
    prompt, report = run(scene, idea="A dog runs.", enhance=False)
    assert "A dog runs." in prompt and "included example prompt" not in report
    assert "enhance is off" in report
    assert run(scene, idea=prompt, first_frame=None)[0].startswith("integrated_multimodal_description:")
    run(scene, enabled=False, first_frame=None)
    nodes.ui.PreviewText.assert_called_with(nodes.WRITER_OFF)
