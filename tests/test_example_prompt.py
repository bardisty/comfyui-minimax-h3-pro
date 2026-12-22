"""Exercise the shipped examples without credentials, guide downloads or a prompt model."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from minimax_h3_pro import context_ir, example_prompt, image_prompt, nodes, ref_ir, remake, remake_prompt

ROOT = Path(__file__).resolve().parents[1]


def workflow(number):
    path = next((ROOT / "example_workflows").glob(number + "_*.json"))
    return json.loads(path.read_text(encoding="utf-8"))


class VideoFile:
    def __init__(self, path, trim=(0, 0), crop=None):
        self.path, self.trim, self.crop = path, trim, crop

    def get_stream_source(self):
        return str(self.path)

    def get_active_trim_window(self):
        return self.trim

    def get_active_crop_rect(self):
        return self.crop

    def get_dimensions(self):
        return self.crop[2:] if self.crop else (1344, 768)


@pytest.fixture(params=["01", "02", "03", "04", "05", "06", "08"])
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
        monkeypatch.setattr(image_prompt.H3ProImagePrompt, attr, unexpected)
    monkeypatch.setattr(image_prompt.guides, "load_image_pe", unexpected)
    monkeypatch.setattr(context_ir, "system_prompt", unexpected)
    monkeypatch.setattr(ref_ir, "system_prompt", unexpected)

    wf = workflow(example)
    graph = wf["nodes"]
    writer = next(n for n in graph if n["type"] == "MiniMaxH3ProContextIR")
    assert writer["properties"]["h3pro_example"] == example
    assert writer["widgets_values"] == list(writer["widgets_values_named"].values())
    args = dict(writer["widgets_values_named"])
    args.pop("control_after_generate")
    assert args["provider"] == example_prompt.PROVIDER
    if example in ("02", "03", "06"):
        # Preserve the actual connections in the queued API graph, without editor metadata.
        queued = {str(n["id"]): {"class_type": n["type"], "inputs": dict(n.get("widgets_values_named", {}))}
                  for n in graph}
        by_id = {n["id"]: n for n in graph}
        for _, src, output, dst, slot, _ in wf["links"]:
            key = by_id[dst]["inputs"][slot]["name"]
            queued[str(dst)]["inputs"][key] = [str(src), output]
        hidden = SimpleNamespace(unique_id=str(writer["id"]), prompt=queued)
        monkeypatch.setattr(nodes.H3ProContextIR, "hidden", hidden, raising=False)
    if example == "08":
        caption, width, height, *_, report = cook_caption()
        assert (width, height) == (5344, 3008)
        assert "included example prompt" in report
        assert caption == (ROOT / "minimax_h3_pro/example_08_caption.txt").read_text(encoding="utf-8").strip()
        assert not image_prompt.lint(caption)
        return dict(args, first_frame=torch.zeros(1, 768, 1344, 3), width=1344, height=768, length=124,
                    example_caption=caption)
    if example in ("03", "06"):
        if example == "06":
            loader = next(n for n in graph if n["type"] == "LoadVideo")
            args["example_video"] = VideoFile(ROOT / "example_workflows/media" / loader["widgets_values_named"]["file"])
        decoder = VideoFile if example == "06" else unexpected
        monkeypatch.setattr(sys.modules["comfy_api.latest"], "InputImpl", SimpleNamespace(VideoFromFile=decoder))
        return dict(args, first_frame=None, width=1344, height=768, length=124)

    # At these draft sizes fit_image needs no ComfyUI resizer. Distinct pixels catch swapped frames.
    width, height = {"01": (608, 480), "02": (608, 480), "04": (640, 480), "05": (480, 608)}[example]
    canvas = next(n for n in graph if n["type"] == "MiniMaxH3ProCanvas")
    loaders = {link: n["widgets_values_named"]["image"] for n in graph if n["type"] == "LoadImage"
               for link in n["outputs"][0]["links"]}
    photos = {}
    for slot in canvas["inputs"]:
        if slot["name"] in ("first_frame", "last_frame") and slot["link"] is not None:
            photo = torch.full((1, height, width, 3), 0.0 if slot["name"] == "first_frame" else 1.0)
            photos[ROOT / "example_workflows/media" / loaders[slot["link"]]] = photo
            args[slot["name"]] = photo.clone()

    def decode(path):
        return SimpleNamespace(get_components=lambda: SimpleNamespace(images=photos[Path(path)]))

    monkeypatch.setattr(sys.modules["comfy_api.latest"], "InputImpl", SimpleNamespace(VideoFromFile=decode))
    if example == "02":
        # Stand in for the four H3-Image outputs with small CPU tensors.
        args["character_refs"] = {f"picture_{i}": torch.full((1, 4, 4, 3), i / 5) for i in range(2, 6)}
    if example == "05":
        # Keep the real trim boundaries but stand in for the MP3 decoder, as for the JPEG above.
        track = torch.arange(2500, dtype=torch.float32).reshape(1, -1) / 2500

        def load(path):
            assert Path(path) == ROOT / "example_workflows/media/hope_is_the_thing_librivox.mp3"
            return track, 100

        monkeypatch.setitem(sys.modules, "comfy_extras.nodes_audio", SimpleNamespace(load=load))
        args["example_audio"] = {"sample_rate": 100, "waveform": track[None, :, 1355:2000].clone()}
    return dict(args, width=width, height=height, length=158 if example in ("02", "05") else 124)


def run(scene, **overrides):
    nodes.H3ProContextIR.execute(**(scene | overrides))
    return nodes.io.NodeOutput.call_args.args


def test_included_prompt_matches_the_workflow(example, scene):
    assert scene["provider"] not in nodes.PROVIDERS
    assert nodes.H3ProContextIR.check_lazy_status(**scene, llm=None) == []
    prompt, report = run(scene)
    assert "included example prompt" in report
    original = "03" if example == "06" else example
    expected = (ROOT / f"minimax_h3_pro/example_{original}.txt").read_text(encoding="utf-8").strip()
    if example == "02":
        assert prompt == expected and "ref2va" in report
        assert "[Shot 2]" in prompt and "We'll see the harbor lights tonight." in prompt
        assert not ref_ir.lint(prompt, 158 / 24, 4, scene["sound"], context_ir.parse_dialogue(scene["dialogue"]))
        return
    assert "integrated_multimodal_description:" in prompt
    mode = {"01": "i2va", "03": "t2va", "04": "fl2va", "05": "i2va", "06": "t2va", "08": "i2va"}[example]
    if example == "04":
        # The node adds the timing line to the three fields from the original Paris render.
        expected = context_ir.alignment_line(mode, 124 / 24) + "\n\n" + expected
        assert "Picture 2 (from Shot 1) aligns with the 5.17-second mark" in prompt
    assert prompt == expected
    if example == "01":
        assert prompt in (ROOT / "README.md").read_text(encoding="utf-8")
    elif example in ("03", "06"):
        assert run(scene, width=864, height=480)[0] == prompt
    assert not context_ir.lint(prompt, mode, scene["length"] / 24, scene["sound"], context_ir.parse_dialogue(scene["dialogue"]))
    assert run(scene, seed=42, claude_model="unused", temperature=0)[0] == prompt


def test_same_prompt_goes_to_preview_and_video(example):
    wf = workflow(example)
    graph = {n["type"]: n for n in wf["nodes"]}
    assert "ComfySwitchNode" not in graph and "PrimitiveStringMultiline" not in graph
    output = graph["MiniMaxH3ProContextIR"]["outputs"][0]
    video = "MiniMaxH3ProReferenceImageToVideo" if example == "02" else "MiniMaxH3ProImageToVideo"
    for node_type, name in (("PreviewAny", "source"), (video, "prompt")):
        assert any(i["link"] in output["links"] for n in wf["nodes"] if n["type"] == node_type
                   for i in n["inputs"] if i["name"] == name)
    for favorite in wf["extra"]["favoritedWidgets"]["favorites"]:
        node = next(n for n in wf["nodes"] if str(n["id"]) == favorite["nodeId"])
        assert favorite["widgetName"] in node["widgets_values_named"]


def test_output_names_are_in_parameters():
    """Otherwise a first clip of your own saves under the sample's name. The races in 09 and 10 name the render, not the
    clip, so they keep theirs."""
    saves = {"SaveVideo", "SaveImage", "FilmCompWriteVideo"}
    for path in sorted((ROOT / "example_workflows").glob("*.json")):
        wf = json.loads(path.read_text(encoding="utf-8"))
        shown = {f["nodeId"] for f in wf["extra"]["favoritedWidgets"]["favorites"] if f["widgetName"] == "filename_prefix"}
        names = {str(n["id"]) for n in wf["nodes"] if n["type"] in saves}
        assert names and shown == (set() if path.name[:2] in ("09", "10") else names), path.name


@pytest.mark.parametrize("changes", [
    {"idea": ""}, {"dialogue": "Hello!"}, {"sound": "silent"}, {"camera": "pan left"}, {"motion": "dynamic"},
    {"music": "piano"}, {"length": 141}, {"last_frame": torch.zeros(1)},
    {"character_refs": {"picture_2": torch.zeros(1)}}, {"prompt_format": "ref2va"}, {"reference_notes": "Alice"},
])
def test_changed_scene_requires_an_explicit_writer(scene, changes):
    if changes.get("prompt_format") == scene["prompt_format"]:
        changes = {"prompt_format": "auto"}
    with pytest.raises(ValueError, match="Choose claude or local LLM"):
        run(scene, **changes)


def test_adding_or_removing_a_first_frame_stops_the_run(scene):
    with pytest.raises(ValueError, match="photo|first frame"):
        run(scene, first_frame=None if scene["first_frame"] is not None else torch.zeros(1, 64, 64, 3))


@pytest.mark.parametrize("example, frame", [("01", "first_frame"), ("02", "first_frame"),
                                           ("04", "first_frame"), ("04", "last_frame"),
                                           ("05", "first_frame")])
def test_changed_pixels_under_the_same_filename_stop_the_run(example, scene, frame):
    scene[frame][0, 0, 0, 0] = 0.5
    with pytest.raises(ValueError, match="photo|first frame|last frame") as error:
        run(scene)
    message = str(error.value)
    assert example_prompt.SCENES[example][frame] in message
    assert "ComfyUI/input/" in message and "rename" in message


@pytest.mark.parametrize("example", ["03"])
def test_text_only_mismatch_explains_how_to_reset_settings(scene):
    with pytest.raises(ValueError, match="original template") as error:
        run(scene, idea="A different scene.")
    assert "ComfyUI/input/" not in str(error.value)


@pytest.mark.parametrize("example", ["02"])
def test_cut_shares_the_portraits_and_allows_new_seeds(scene):
    graph = nodes.H3ProContextIR.hidden.prompt
    writer = graph["7"]["inputs"]
    video = graph["14"]["inputs"]
    assert writer["enabled"] == ["40", 0] and graph["40"]["inputs"]["value"] is True
    assert writer["first_frame"] == video["first_frame"] == ["4", 0]
    for i, source in enumerate((["36", 0], ["36", 1], ["38", 0], ["38", 1]), 2):
        slot = f"character_refs.picture_{i}"
        assert writer[slot] == video[slot] == source
    original = run(scene)[0]
    graph["38"]["inputs"]["seed"] += 1
    refs = dict(scene["character_refs"], picture_4=torch.ones(1, 4, 4, 3))
    assert run(scene, character_refs=refs, seed=42)[0] == original


@pytest.mark.parametrize("example", ["02"])
@pytest.mark.parametrize("node, changes", [
    ("36", {"subject": "the woman"}), ("38", {"view_2": "front portrait"}),
    ("36", {"image": ["5", 0]}), ("38", {"extra": "wearing glasses"}), ("38", {"tone": "color"}),
    ("7", {"character_refs.picture_3": ["36", 0]}), ("7", {"character_refs.picture_4": ["36", 0]}),
])
def test_cut_requires_the_original_subjects_and_picture_order(scene, node, changes):
    nodes.H3ProContextIR.hidden.prompt[node]["inputs"].update(changes)
    with pytest.raises(ValueError, match="character references"):
        run(scene)


@pytest.mark.parametrize("example", ["02"])
def test_cut_rejects_missing_and_extra_views_but_accepts_a_pasted_prompt(scene):
    edited = run(scene)[0].replace("harbor lights", "city lights")
    for change in (dict(picture_2=None), dict(picture_6=torch.zeros(1, 4, 4, 3))):
        refs = scene["character_refs"] | change
        with pytest.raises(ValueError, match="character references"):
            run(scene, character_refs=refs)
        assert run(scene, character_refs=refs, idea=edited, dialogue="")[0] == edited


@pytest.mark.parametrize("example", ["04"])
def test_paris_requires_both_frames_in_order(scene):
    with pytest.raises(ValueError, match="last frame"):
        run(scene, last_frame=None)
    with pytest.raises(ValueError, match="first frame, last frame"):
        run(scene, first_frame=scene["last_frame"], last_frame=scene["first_frame"])


def test_portrait_uses_the_same_excerpt_for_preview_lip_sync_and_both_saves():
    graph = workflow("05")["nodes"]
    trim = next(n for n in graph if n["type"] == "TrimAudioDuration")
    length = next(n for n in graph if n["type"] == "PrimitiveFloat")
    assert trim["widgets_values_named"]["start_index"] == 13.55
    assert length["widgets_values_named"]["value"] == 6.45
    receivers = {(n["type"], slot["name"]) for n in graph for slot in n["inputs"]
                 if slot["link"] in length["outputs"][0]["links"]}
    assert receivers == {("TrimAudioDuration", "duration"), ("MiniMaxH3ProCanvas", "seconds")}
    receivers = sorted((n["type"], slot["name"]) for n in graph for slot in n["inputs"]
                       if slot["link"] in trim["outputs"][0]["links"])
    assert receivers == sorted([("MiniMaxH3ProContextIR", "example_audio"), ("MiniMaxH3ProImageToVideo", "drive_audio"),
                                ("PreviewAudio", "audio"), ("CreateVideo", "audio"), ("CreateVideo", "audio")])


@pytest.mark.parametrize("example", ["05"])
def test_included_prompt_checks_the_recording_and_exact_trim(scene):
    audio = scene["example_audio"]
    waveform = audio["waveform"]
    for other in (None, dict(audio, sample_rate=200), dict(audio, waveform=waveform[..., 1:]),
                  dict(audio, waveform=waveform.roll(1, -1))):
        with pytest.raises(ValueError, match="recording or trim") as error:
            run(scene, example_audio=other)
        assert "hope_is_the_thing_librivox.mp3" in str(error.value)


@pytest.mark.parametrize("example, media", [("05", "example_audio"), ("06", "example_video"), ("08", "example_caption")])
def test_only_the_included_prompt_requests_the_sample_media(scene, media, monkeypatch):
    lazy = nodes.H3ProContextIR.check_lazy_status
    args = scene | {media: None, "llm": None}
    assert lazy(**args) == [media]
    assert lazy(**dict(args, provider="claude")) == []
    # the local writer may look its own prompt up first; it still asks for llm, never for the sample media
    with monkeypatch.context() as local:
        local.setattr(nodes.H3ProContextIR, "_local_key", lambda **inputs: None)
        assert lazy(**dict(args, provider=nodes.PROVIDERS[1])) == ["llm"]
    assert lazy(**dict(args, enabled=False)) == []
    assert lazy(**dict(args, enhance=False)) == []
    prompt, _ = run(scene)
    assert lazy(**dict(args, idea=prompt)) == []
    assert run(scene, idea=prompt, **{media: None})[0] == prompt


@pytest.mark.parametrize("example", ["06"])
def test_refine_cannot_fall_back_to_the_text_example(scene):
    prompt, _ = run(scene)
    hidden = nodes.H3ProContextIR.hidden
    writer = hidden.prompt[hidden.unique_id]["inputs"]
    # A different loader still supplying the original knight clip must not validate another video.
    hidden.prompt["other"] = {"class_type": "LoadVideo", "inputs": {"file": "another.mp4"}}
    components = next(n for n in hidden.prompt.values() if n["class_type"] == "GetVideoComponents")
    components["inputs"]["video"] = ["other", 0]
    with pytest.raises(ValueError, match="example_video"):
        run(scene)
    del writer["example_video"]
    del scene["example_video"]
    with pytest.raises(ValueError, match="example_video"):
        run(scene)
    assert run(scene, idea=prompt)[0] == prompt
    assert "enhance is off" in run(scene, enhance=False)[1]


@pytest.mark.parametrize("example", ["03"])
def test_text_example_ignores_an_unrelated_video(scene):
    hidden = nodes.H3ProContextIR.hidden
    hidden.prompt["other"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["loader", 0]}}
    assert "included example prompt" in run(scene)[1]


@pytest.mark.parametrize("example", ["06"])
def test_refine_without_crop_getter_still_checks_crop_trim_and_file(scene, monkeypatch, tmp_path):
    monkeypatch.delattr(VideoFile, "get_active_crop_rect")
    assert "included example prompt" in run(scene)[1]
    sample = scene["example_video"].path
    changed = tmp_path / sample.name
    changed.write_bytes(b"another video")
    for video in (VideoFile(sample, crop=(0, 0, 320, 240)), VideoFile(sample, trim=(1, 5)), VideoFile(changed)):
        with pytest.raises(ValueError, match="original knight video"):
            run(scene, example_video=video)


@pytest.mark.parametrize("example", ["06"])
def test_refine_checks_the_saved_clip_even_under_the_same_name(scene, tmp_path):
    sample = scene["example_video"].path
    path = tmp_path / sample.name
    original = sample.read_bytes()
    path.write_bytes(original)
    prompt, _ = run(scene, example_video=VideoFile(path))
    changed = tmp_path / "other" / sample.name
    changed.parent.mkdir()
    changed.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    for video in (VideoFile(changed), VideoFile(path, trim=(0, 5)), VideoFile(path, crop=(0, 0, 320, 240)), object()):
        with pytest.raises(ValueError, match="Paste your clip's full prompt") as error:
            run(scene, example_video=video)
        assert sample.name in str(error.value) and "rename" in str(error.value)
    edited = prompt.replace("medieval knight", "medieval rider")
    assert edited != prompt
    assert run(scene, example_video=VideoFile(changed), idea=edited, dialogue="", music="")[0] == edited


@pytest.mark.parametrize("example", ["06", "10"])
def test_refine_uses_one_clip_for_timing_frames_and_sound(example):
    nodes = workflow(example)["nodes"]
    graph = {n["type"]: n for n in nodes}

    def connected(source, output, target, name):
        targets = [n for n in nodes if n["type"] == target]
        assert targets
        for node in targets:
            slot = next(s for s in node["inputs"] if s["name"] == name)
            assert slot["link"] in graph[source]["outputs"][output]["links"]

    assert graph["LoadVideo"]["widgets_values_named"]["file"] == "knight_turbo.mp4"
    connected("LoadVideo", 0, "MiniMaxH3ProVideoTo24", "video")
    connected("MiniMaxH3ProVideoTo24", 0, "GetVideoComponents", "video")
    connected("GetVideoComponents", 0, "GetImageSize", "image")
    connected("GetImageSize", 2, "ComfyMathExpression", "values.a")
    assert graph["ComfyMathExpression"]["widgets_values"] == ["a / 24"]
    connected("ComfyMathExpression", 0, "MiniMaxH3ProCanvas", "seconds")
    connected("GetVideoComponents", 0, "MiniMaxH3ProCanvas", "first_frame")
    if example == "06":
        connected("MiniMaxH3ProVideoTo24", 0, "MiniMaxH3ProContextIR", "example_video")
        connected("MiniMaxH3ProCanvas", 4, "MiniMaxH3ProContextIR", "length")
        connected("MiniMaxH3ProCanvas", 4, "MiniMaxH3ProImageToVideo", "length")
        connected("ImageFromBatch", 0, "CreateVideo", "images")
    else:
        connected("MiniMaxH3ProCanvas", 4, "MiniMaxH3ImageToVideo", "length")
        connected("MiniMaxH3ImageToVideo", 0, "MiniMaxH3ProHiResPass", "positive")
        assert graph["MiniMaxH3ProHiResPass"]["widgets_values_named"]["freeze_audio"]
    connected("MiniMaxH3ProEncodeFrames", 0, "MiniMaxH3LatentUpscaleWithModel", "samples")
    connected("MiniMaxH3LatentUpscaleWithModel", 0, "MiniMaxH3ProHiResPass", "samples")
    connected("GetVideoComponents", 0, "ImageScale", "image")
    connected("ImageScale", 0, "MiniMaxH3ProEncodeFrames", "frames")
    connected("GetVideoComponents", 2, "MiniMaxH3ProEncodeFrames", "fps")
    connected("MiniMaxH3ProEncodeFrames", 1, "ImageFromBatch", "length")
    for target in ("MiniMaxH3ProEncodeFrames", "CreateVideo"):
        connected("GetVideoComponents", 1, target, "audio")


@pytest.mark.parametrize("example", ["03"])
def test_editing_the_finished_knight_dialogue_skips_the_writer(scene):
    original, _ = run(scene)
    edited = original.replace("Obviously. I am not a barbarian.", "Of course. Make it two.")
    assert edited != original
    prompt, report = run(scene, idea=edited, dialogue="", music="")
    assert prompt == edited
    assert "as written" in report


@pytest.mark.parametrize("example", ["03"])
@pytest.mark.parametrize("benchmark", ["09", "10"])
def test_knight_benchmark_shows_the_original_request_and_uses_the_same_prompt(scene, benchmark):
    graph = workflow(benchmark)["nodes"]
    request = [scene["idea"], *scene["dialogue"].splitlines(), scene["music"]]
    assert any(all(line in n["widgets_values"][0] for line in request) for n in graph if n["type"] == "MarkdownNote")
    encoder = next(n for n in graph if n["type"] == "MiniMaxH3ImageToVideo")
    prompt, _ = run(scene)
    assert encoder["widgets_values_named"]["prompt"] == prompt
    assert encoder["widgets_values"] == [prompt, scene["width"], scene["height"], scene["length"]]


@pytest.mark.parametrize("benchmark", ["09", "10"])
def test_knight_benchmark_shares_the_sampler_inputs_and_times_the_matching_frames(benchmark):
    wf = workflow(benchmark)
    nodes_by_id = {n["id"]: n for n in wf["nodes"]}
    links = {link[0]: link[1] for link in wf["links"]}

    def source(node, name):
        slot = next(i for i in node["inputs"] if i["name"] == name)
        return nodes_by_id[links[slot["link"]]]

    results = next(n for n in wf["nodes"] if n["type"] == "MiniMaxH3ProRaceResults")
    frames = [source(results, "frames_" + side) for side in ("a", "b")]
    decodes = frames
    if benchmark == "10":
        assert all(trim["type"] == "ImageFromBatch" for trim in frames)
        decodes = [source(trim, "image") for trim in frames]
        # The individual saves and the comparison must show the same trimmed frames.
        videos = [source(n, "images") for n in wf["nodes"] if n["type"] == "CreateVideo"]
        assert sorted(n["id"] for n in videos) == sorted(n["id"] for n in [*frames, results])
    stock, pro = [source(decode, "samples") for decode in decodes]
    for name in ("noise", "sampler", "sigmas", "latent_image"):
        assert source(stock, name) is source(pro, name)
    assert source(stock, "noise")["widgets_values_named"]["control_after_generate"] == "fixed"
    expected = "MiniMaxH3ProHiResPass" if benchmark == "10" else "MiniMaxH3ImageToVideo"
    assert source(stock, "latent_image")["type"] == expected
    for sampler, side, label in ((stock, "a", "stock"), (pro, "b", "H3 Pro")):
        guider = source(sampler, "guider")
        assert source(guider, "conditioning") is source(stock, "latent_image")
        timer = source(results, "stopwatch_" + side)
        assert source(guider, "model") is timer
        assert timer["widgets_values_named"]["label"] == label
    shifted = source(source(results, "stopwatch_a"), "model")
    fast = source(source(results, "stopwatch_b"), "model")
    assert fast["type"] == "MiniMaxH3ProFastSampling" and fast["widgets_values_named"]["speed"] == "auto"
    assert shifted["type"] == "MiniMaxH3SigmaShift"
    assert source(fast, "model") is shifted
    assert source(source(stock, "sigmas"), "model") is shifted


def test_manual_and_disabled_modes_never_use_the_example_text(scene, example):
    prompt, report = run(scene, idea="A dog runs.", enhance=False)
    assert "A dog runs." in prompt and "included example prompt" not in report
    assert "enhance is off" in report
    if example == "02":
        assert run(scene, idea=prompt)[0] == prompt
    else:
        assert run(scene, idea=prompt, first_frame=None, last_frame=None)[0].startswith("integrated_multimodal_description:")
    run(scene, enabled=False, first_frame=None)
    nodes.ui.PreviewText.assert_called_with(nodes.WRITER_OFF)


def cook_caption(**overrides):
    writer = next(n for n in workflow("08")["nodes"] if n["type"] == "MiniMaxH3ProImagePrompt")
    assert writer["properties"]["h3pro_example"] == "08"
    args = dict(writer["widgets_values_named"])
    assert writer["widgets_values"] == list(args.values())
    assert args["provider"] == example_prompt.PROVIDER
    args.pop("control_after_generate")
    assert image_prompt.H3ProImagePrompt.check_lazy_status(**args, llm=None) == []
    image_prompt.H3ProImagePrompt.execute(**(args | overrides))
    return nodes.io.NodeOutput.call_args.args


@pytest.mark.parametrize("example", ["08"])
def test_cook_can_reroll_the_still_but_changing_its_caption_requires_a_new_prompt(scene):
    assert cook_caption(seed=42, megapixels=4)[0] == scene["example_caption"]
    with pytest.raises(ValueError, match="keyframe idea"):
        cook_caption(idea="A baker.")
    with pytest.raises(ValueError, match="aspect ratio"):
        cook_caption(aspect_ratio="9:16")
    caption = cook_caption(idea="A baker.", enhance=False)[0]
    assert caption == "A baker."
    for other in (caption, None):
        with pytest.raises(ValueError, match="keyframe caption"):
            run(scene, example_caption=other)
    prompt, _ = run(scene, first_frame=torch.ones_like(scene["first_frame"]))
    assert "<d>[English] Thirty seconds on the fire. Any longer and they go soft.</d>" in prompt
    edited = prompt.replace("Thirty seconds on the fire. Any longer and they go soft.", "Grab a bowl.")
    assert run(scene, idea=edited, dialogue="", example_caption=None)[0] == edited


def test_cook_uses_the_previewed_caption_and_approved_frame_for_both_passes():
    wf = workflow("08")
    graph = {n["type"]: n for n in wf["nodes"]}
    links = {link[0]: tuple(link[1:3]) for link in wf["links"]}

    def origin(node_type, name):
        slot = next(i for i in graph[node_type]["inputs"] if i["name"] == name)
        return links[slot["link"]]

    caption = (graph["MiniMaxH3ProImagePrompt"]["id"], 0)
    video = "MiniMaxH3ProContextIR"
    assert origin("MiniMaxH3ImageConditioning", "prompt") == origin(video, "example_caption") == caption
    assert origin("PhotoFinishQAGate", "text") == caption
    previews = {links[n["inputs"][0]["link"]] for n in wf["nodes"] if n["type"] == "PreviewAny" and not n["mode"]}
    assert previews == {caption, (graph[video]["id"], 0)}
    canvas, size = "MiniMaxH3ProCanvas", "MiniMaxH3ProHiResSize"
    # both sizes are fitted from the approved still, so pass 2 keeps its detail
    assert origin(canvas, "first_frame") == origin(size, "first_frame") == (graph["PhotoFinishQAGate"]["id"], 0)
    assert origin(video, "first_frame") == origin("MiniMaxH3ProImageToVideo", "first_frame") == (graph[canvas]["id"], 0)
    assert origin("MiniMaxH3ProHiResPass", "first_frame") == (graph[size]["id"], 2)


@pytest.fixture(params=["07", "11", "12"])
def remake_example(request):
    return request.param


@pytest.fixture
def shot(monkeypatch, remake_example):
    def unexpected(*args, **kwargs):
        pytest.fail("The included window prompts must not invoke a writer or prepare a request")

    for attr in ("_prompt_key", "_recall", "_remember"):
        monkeypatch.setattr(nodes, attr, unexpected)
    for attr in ("contact_sheet", "detect_cuts", "system_prompt"):
        monkeypatch.setattr(remake_prompt, attr, unexpected)
    monkeypatch.setattr(ref_ir, "system_prompt", unexpected)
    monkeypatch.setattr(remake_prompt.RemakePrompt, "_write", unexpected)
    monkeypatch.setattr(sys.modules["comfy_api.latest"], "InputImpl", SimpleNamespace(VideoFromFile=VideoFile))
    wf = workflow(remake_example)
    graph = {n["type"]: n for n in wf["nodes"]}
    writer = graph["MiniMaxH3ProRemakePrompt"]
    assert writer["properties"]["h3pro_example"] == remake_example
    assert writer["widgets_values"] == list(writer["widgets_values_named"].values())
    args = dict(writer["widgets_values_named"])
    args.pop("control_after_generate")
    assert args["provider"] == example_prompt.PROVIDER
    clip = graph["LoadVideo"]["widgets_values_named"]["file"]
    edit = graph["PrimitiveStringMultiline"]["widgets_values_named"]["value"]
    if remake_example == "12":
        args["idea"] = edit
        args["pins"] = str(graph["PrimitiveInt"]["widgets_values_named"]["value"])
        template = next(n for n in wf["nodes"] if n.get("title") == "Repaint instructions")
        edit = template["widgets_values_named"]["f_string"].format(a=edit)
    return dict(args, source=torch.zeros(294, 4, 4, 3), ref_1=torch.ones(1, 4, 4, 3), fps=24,
                example_video=VideoFile(ROOT / "example_workflows/media" / clip), example_edit=edit)


def run_remake(shot, **changes):
    remake_prompt.RemakePrompt.execute(**(shot | changes))
    return nodes.io.NodeOutput.call_args.args


def test_remake_without_crop_getter(shot, remake_example, monkeypatch):
    monkeypatch.delattr(VideoFile, "get_active_crop_rect")
    assert run_remake(shot)[0] == (ROOT / f"minimax_h3_pro/example_{remake_example}.txt").read_text(encoding="utf-8").strip()


def test_remake_includes_all_three_window_prompts(shot, remake_example):
    prompt, pins, chunk, overlap, hold, report = run_remake(shot)
    assert prompt == (ROOT / f"minimax_h3_pro/example_{remake_example}.txt").read_text(encoding="utf-8").strip()
    frame = 84 if remake_example == "11" else 72
    assert (pins, chunk, overlap, hold) == (str(frame), 124, 39, 17)
    parts = prompt.split(remake_prompt.SEPARATOR)
    assert len(set(parts)) == len(parts) == 3
    assert all(not remake_prompt.lint(part, chunk, 1, shot["task"]) for part in parts)
    assert remake.split_prompts(prompt, 3) == parts
    assert f"00:{frame / 24:06.3f}" in parts[0]
    assert ["<Picture 1> (reference only)" in part for part in parts] == [False, True, True]
    assert f"Picture 1 at {frame}" in report and "included example prompt" in report
    for span in ("0-123", "85-208", "170-293"):
        assert "frames " + span in report
    assert run_remake(shot, seed=15, claude_model="unused", temperature=0)[0] == prompt


@pytest.mark.parametrize("changes", [
    {"idea": "The dancer becomes a sailor."}, {"soundtrack": "Piano"},
    {"chunk_frames": 107}, {"overlap_frames": 56}, {"hold_frames": 34}, {"pins": "73"},
    {"ref_2": torch.zeros(1, 4, 4, 3), "pins": "72, 185"}, {"source": torch.zeros(293, 4, 4, 3)},
    {"example_edit": "Replace the dancer with a sailor."}, {"example_edit": None}, {"example_video": None},
])
def test_changed_remake_requires_an_explicit_writer(shot, changes):
    with pytest.raises(ValueError, match="Choose claude or local LLM"):
        run_remake(shot, **changes)


def test_remake_rejects_mixed_sample_clips_and_tasks(shot, remake_example):
    other = example_prompt.REMAKE_SCENES["07" if remake_example == "11" else "11"]
    with pytest.raises(ValueError, match="source clip") as error:
        run_remake(shot, example_video=VideoFile(ROOT / "example_workflows/media" / other["video"]))
    assert shot["example_video"].path.name in str(error.value) and "rename" in str(error.value)
    with pytest.raises(ValueError, match="task"):
        run_remake(shot, task=other["inputs"]["task"])


def test_remake_only_checks_sample_inputs_in_included_mode(shot):
    lazy = remake_prompt.RemakePrompt.check_lazy_status
    args = dict(shot, llm=None, example_video=None, example_edit=None)
    assert lazy(**args) == ["example_video", "example_edit"]
    assert lazy(**shot, llm=None) == []
    assert lazy(**dict(args, enabled=False)) == []
    assert lazy(**dict(args, provider="claude")) == []
    assert lazy(**dict(args, provider=nodes.PROVIDERS[1])) == ["llm"]
    edited = run_remake(shot)[0].replace("Santa Claus", "a sailor")
    assert lazy(**dict(args, idea=edited)) == []
    prompt, *_, report = run_remake(args, idea=edited)
    assert prompt == edited and "as written" in report
    run_remake(args, enabled=False, idea="A sailor.")
    nodes.ui.PreviewText.assert_called_with(nodes.WRITER_OFF)


@pytest.mark.parametrize("remake_example", ["07", "11"])
def test_remake_preview_and_sampler_share_the_repaint_pins_and_prompts(remake_example):
    wf = workflow(remake_example)
    by_type = {n["type"]: n for n in wf["nodes"]}
    links = {link[0]: tuple(link[1:3]) for link in wf["links"]}

    def origin(node_type, name):
        slot = next(i for i in by_type[node_type]["inputs"] if i["name"] == name)
        return links[slot["link"]]

    writer, sampler = "MiniMaxH3ProRemakePrompt", "MiniMaxH3ProRemakeHoldSampler"
    assert origin(writer, "example_edit") == origin("MiniMaxH3ImageConditioning", "prompt")
    assert origin(writer, "example_video") == origin("GetVideoComponents", "video")
    assert origin("ImageFromBatch", "batch_index") == origin("StringFormat", "values.a")
    frame, task = (72, "swap") if remake_example == "07" else (84, "edit")
    assert by_type["PrimitiveInt"]["widgets_values_named"]["value"] == frame
    assert by_type[writer]["widgets_values_named"]["task"].startswith(task)
    lora = by_type["LoraLoaderBypassModelOnly"]["widgets_values_named"]["lora_name"]
    assert lora == f"viggle_remake_{task}_comfyui.safetensors"
    assert origin(writer, "enabled") == (by_type["PrimitiveBoolean"]["id"], 0)
    assert by_type["PrimitiveBoolean"]["widgets_values_named"]["value"] is True
    assert origin(writer, "ref_1") == origin(sampler, "ref_1") == (by_type["VAEDecode"]["id"], 0)
    previews = {links[n["inputs"][0]["link"]] for n in wf["nodes"] if n["type"] == "PreviewImage"}
    assert previews == {(by_type["ImageFromBatch"]["id"], 0), origin(writer, "ref_1")}
    assert origin(writer, "source") == origin(sampler, "source") == (by_type["GetVideoComponents"]["id"], 0)
    assert origin("PreviewAny", "source") == origin(sampler, "prompt")
    for slot, name in enumerate(("prompt", "pins", "chunk_frames", "overlap_frames", "hold_frames")):
        assert origin(sampler, name) == (by_type[writer]["id"], slot)
    assert origin(sampler, "audio") == (by_type["GetVideoComponents"]["id"], 1)
    assert origin("CreateVideo", "audio") == (by_type[sampler]["id"], 1)


@pytest.mark.parametrize("remake_example", ["12"])
def test_film_face_prompt_uses_the_same_character_and_swap(shot):
    wf = workflow("12")
    graph = {n["type"]: n for n in wf["nodes"]}
    writer = graph["MiniMaxH3ProContextIR"]
    assert writer["properties"]["h3pro_example"] == "12"
    assert writer["widgets_values"] == list(writer["widgets_values_named"].values())
    face = dict(writer["widgets_values_named"])
    face.pop("control_after_generate")
    assert face["provider"] == example_prompt.PROVIDER
    template = next(n for n in wf["nodes"] if n.get("title") == "Describe the finished close-up")
    face.update(idea=template["widgets_values_named"]["f_string"].format(a=shot["idea"]),
                width=512, height=512, length=294, first_frame=torch.zeros(1, 4, 4, 3),
                character_refs={"picture_2": shot["ref_1"]}, example_swap=run_remake(shot)[0])
    lazy = nodes.H3ProContextIR.check_lazy_status
    assert lazy(**dict(face, example_swap=None), llm=None) == ["example_swap"]
    assert lazy(**dict(face, provider="claude", example_swap=None)) == []
    assert lazy(**dict(face, enabled=False, example_swap=None)) == []
    prompt, report = run(face)
    assert prompt == (ROOT / "minimax_h3_pro/example_12_face.txt").read_text(encoding="utf-8").strip()
    assert "included example prompt" in report and "ref2va" in report
    assert not ref_ir.lint(prompt, face["length"] / 24, 1, face["sound"], [])
    assert run(face, first_frame=torch.ones(1, 4, 4, 3), seed=42)[0] == prompt
    for change in (dict(idea="A sailor"), dict(reference_notes="A sailor"), dict(length=124),
                   dict(example_swap=None), dict(example_swap=face["example_swap"].replace("Santa Claus", "a sailor")),
                   dict(first_frame=None), dict(last_frame=shot["ref_1"]), dict(character_refs={}),
                   dict(character_refs={"picture_3": shot["ref_1"]}), dict(prompt_format="auto")):
        with pytest.raises(ValueError, match="Choose claude or local LLM"):
            run(face, **change)
    edited = prompt.replace("Santa Claus", "a sailor")
    assert lazy(**dict(face, idea=edited, example_swap=None)) == []
    assert run(face, idea=edited, example_swap=None)[0] == edited


def test_film_controls_and_previews_follow_set_get_pairs():
    wf = workflow("12")
    graph = {n["id"]: n for n in wf["nodes"]}
    links = {link[0]: tuple(link[1:3]) for link in wf["links"]}
    setters = {n["widgets_values"][0]: n for n in wf["nodes"] if n["type"] == "SetNode"}

    def origin(node_id, name):
        slot = next(i for i in graph[node_id]["inputs"] if i["name"] == name)
        source, index = links[slot["link"]]
        if graph[source]["type"] == "GetNode":
            setter = setters[graph[source]["widgets_values"][0]]
            return links[setter["inputs"][0]["link"]]
        return source, index

    assert origin(611, "idea") == origin(602, "values.a") == origin(604, "values.a") == (600, 0)
    assert origin(611, "example_video") == origin(4, "video") == (3, 0)
    assert origin(611, "example_edit") == origin(10, "prompt") == (602, 0)
    assert origin(611, "fps") == origin(22, "fps") == (4, 2)
    assert origin(5, "batch_index") == origin(603, "values.a") == origin(76, "index") == (99, 0)
    assert origin(611, "ref_1") == origin(22, "ref_1") == origin(14, "images") == (13, 0)
    assert origin(956, "images") == (5, 0)
    assert origin(612, "source") == origin(613, "example_swap") == origin(22, "prompt") == (611, 0)
    assert origin(613, "idea") == (604, 0)
    assert origin(613, "first_frame") == origin(78, "ref_images.ref_image_0") == (76, 0)
    assert origin(613, "character_refs.picture_2") == origin(78, "ref_images.ref_image_1") == (13, 0)
    assert origin(878, "source") == (953, 0)
    assert origin(953, "switch") == (43, 0)
    assert origin(953, "on_true") == origin(78, "prompt") == (613, 0)
