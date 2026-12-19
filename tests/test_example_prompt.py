"""Exercise the actual Example 01 settings without credentials, guide downloads or a prompt model."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from minimax_h3_pro import context_ir, example_prompt, nodes

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = json.loads((ROOT / "examples/01_animate_an_old_photo.json").read_text(encoding="utf-8"))
NODES = {node["type"]: node for node in WORKFLOW["nodes"]}
WRITER = NODES["MiniMaxH3ProContextIR"]


@pytest.fixture
def scene(monkeypatch):
    import sys

    def unexpected(*args, **kwargs):
        pytest.fail("The included prompt must not touch a writer, guide or the user's prompt cache")

    for attr in ("_recall", "_remember", "_prompt_key"):
        monkeypatch.setattr(nodes, attr, unexpected)
    for attr in ("_claude", "_local"):
        monkeypatch.setattr(nodes.H3ProContextIR, attr, unexpected)
    monkeypatch.setattr(context_ir, "system_prompt", unexpected)

    # At this draft size fit_image needs no ComfyUI resizer. Stub only the decoder.
    photo = torch.zeros(1, 480, 608, 3)

    def decode(path):
        assert Path(path) == ROOT / "examples/media" / NODES["LoadImage"]["widgets_values_named"]["image"]
        return SimpleNamespace(get_components=lambda: SimpleNamespace(images=photo))

    monkeypatch.setattr(sys.modules["comfy_api.latest"], "InputImpl", SimpleNamespace(VideoFromFile=decode))
    args = dict(WRITER["widgets_values_named"])
    args.pop("control_after_generate")
    return dict(args, first_frame=photo.clone(), width=608, height=480, length=124)


def run(scene, **overrides):
    nodes.H3ProContextIR.execute(**(scene | overrides))
    return nodes.io.NodeOutput.call_args.args


def test_included_prompt_matches_the_workflow_and_readme(scene):
    assert WRITER["properties"]["h3pro_example"] == example_prompt.SCENE["id"]
    assert WRITER["widgets_values"] == list(WRITER["widgets_values_named"].values())
    assert scene["provider"] == example_prompt.PROVIDER
    assert scene["provider"] not in nodes.PROVIDERS  # Remake shares the two ordinary writers
    assert nodes.H3ProContextIR.check_lazy_status(**scene, llm=None) == []
    prompt, report = run(scene)
    assert "included example prompt" in report
    assert "integrated_multimodal_description:" in prompt
    assert prompt in (ROOT / "README.md").read_text(encoding="utf-8")
    assert not context_ir.lint(prompt, "i2va", 124 / 24, scene["sound"], context_ir.parse_dialogue(scene["dialogue"]))
    assert run(scene, seed=42, claude_model="unused", temperature=0)[0] == prompt


@pytest.mark.parametrize("changes", [
    {"idea": ""}, {"dialogue": ""}, {"sound": "silent"}, {"camera": "static"}, {"motion": "subtle"},
    {"music": "piano"}, {"length": 141}, {"first_frame": None}, {"last_frame": torch.zeros(1)},
    {"character_refs": {"picture_2": torch.zeros(1)}}, {"prompt_format": "ref2va"}, {"reference_notes": "Alice"},
])
def test_changed_scene_requires_an_explicit_writer(scene, changes):
    with pytest.raises(ValueError, match="Choose claude or local LLM"):
        run(scene, **changes)


def test_changed_pixels_under_the_same_filename_stop_the_run(scene):
    scene["first_frame"][0, 0, 0, 0] = 1
    with pytest.raises(ValueError, match="photo"):
        run(scene)


def test_manual_and_disabled_modes_never_use_the_example_text(scene):
    prompt, report = run(scene, idea="A dog runs.", enhance=False)
    assert "A dog runs." in prompt and "harbor lights" not in prompt
    assert "enhance is off" in report
    assert run(scene, idea=prompt, first_frame=None)[0].startswith("integrated_multimodal_description:")
    run(scene, enabled=False, first_frame=None)
    nodes.ui.PreviewText.assert_called_with(nodes.WRITER_OFF)
