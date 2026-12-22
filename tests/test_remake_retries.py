"""Remake Chunked Sampler's retries: seeds for single windows, rendering only the first windows, the schedule it picks from
the prompt, and what it says before and while it renders."""

import pathlib
import sys
import types

import pytest
import torch
from test_run_info import classify

from minimax_h3_pro import remake, remake_prompt

SWAP = "summary: %s The dancer ..." % remake.TASK_TAGS["swap"]
EDIT = "summary: %s Snow falls ..." % remake.TASK_TAGS["edit"]
SOURCE = torch.zeros(294, 32, 32, 3)  # three windows: 0-123, 85-208, 170-293
AUDIO = {"waveform": torch.zeros(1, 2, round(294 / 24 * 32000)), "sample_rate": 32000}


class Nested:
    def __init__(self, tensors):
        self._t = tuple(tensors)

    def unbind(self):
        return self._t


class Sampler:
    def __init__(self, name):
        self.name = name


class Model:
    def clone(self):
        return self

    def add_wrapper_with_key(self, *a, **k):
        pass


class Clip:
    def tokenize(self, s):
        return {"qwen3vl_32b": [[(len(s), 1.0)]]}

    def encode_from_tokens_scheduled(self, toks):
        return [[torch.zeros(1, 2, 4), {}]]


class Vae:
    def encode(self, frames):
        return torch.zeros(1, 24, 1 if frames.shape[0] == 1 else remake.frames_to_latents(int(frames.shape[0])), 30, 30)

    def decode(self, z):
        return torch.zeros(1, (z.shape[2] - 2) // 5 * 17 + 5, 32, 32, 3)


class AudioVae:
    def encode(self, wav):
        return torch.zeros(1, 32, 2, 207)


@pytest.fixture
def sampler(monkeypatch):
    """The node with its models stubbed out. run() returns (frames, audio, report) and records what it rendered."""
    rendered, said, clock = [], [], [0.0]

    class Guider:
        def __init__(self, m):
            pass

        def set_conds(self, c):
            pass

        def sample(self, noise, samples, sampler, sigmas, seed=0, **kw):
            rendered.append((seed, sampler, [round(float(s), 6) for s in sigmas]))
            clock[0] += 95
            return samples

    monkeypatch.setattr(remake, "_CACHE", remake.collections.OrderedDict())
    monkeypatch.setattr(remake.refgen, "_encode_views_shared_prefix", lambda *a, **k: None)
    monkeypatch.setattr(remake.comfy.model_management, "intermediate_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(remake.comfy.nested_tensor, "NestedTensor", Nested)
    monkeypatch.setattr(remake.comfy.sample, "fix_empty_latent_channels", lambda m, s: s)
    monkeypatch.setattr(remake.comfy.samplers, "sampler_object", Sampler, raising=False)
    monkeypatch.setattr(remake, "_EULER", None)
    monkeypatch.setattr(remake.comfy.utils, "ProgressBar", lambda n: types.SimpleNamespace(update=lambda _: None))
    monkeypatch.setattr(remake.node_helpers, "conditioning_set_values", lambda c, v: c)
    monkeypatch.setattr(remake.io, "NodeOutput", lambda *a, **k: a)
    monkeypatch.setattr(remake.ui, "PreviewText", lambda t: t)
    monkeypatch.setattr(remake, "_resize", lambda img, w, h, m="lanczos": img)
    monkeypatch.setattr(remake, "_stretch", lambda img, w, h: img)
    monkeypatch.setattr(remake.progress, "say", lambda node, text: said.append(text))
    monkeypatch.setattr(remake.time, "monotonic", lambda: clock[0])
    monkeypatch.setitem(sys.modules, "comfy.audio", types.ModuleType("comfy.audio"))
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_custom_sampler", types.SimpleNamespace(Guider_Basic=Guider))
    monkeypatch.setitem(sys.modules, "latent_preview", types.SimpleNamespace(prepare_callback=lambda *a, **k: None))

    fixed = dict(model=Model(), clip=Clip(), vae=Vae(), audio_vae=AudioVae(), source=SOURCE, prompt=SWAP,
                 ref_1=torch.zeros(1, 32, 32, 3), pins="", short_edge=480, chunk_frames=124, overlap_frames=39,
                 hold_frames=17, keyframe_until=0.9, seed=42, window_seeds="", windows_to_render=0)

    def run(**changed):
        rendered.clear()
        said.clear()
        return remake.RemakeHoldSampler.execute(**{**fixed, **changed})

    run.seeds = lambda: [seed for seed, _, _ in rendered]
    run.rendered, run.said = rendered, said
    return run


@pytest.mark.parametrize("text, seeds", [
    ("", {}), ("  ", {}), ("2:900", {2: 900}), ("2:900, 3:901", {2: 900, 3: 901}), ("2: 900\n3 :901", {2: 900, 3: 901}),
    ("12:0;", {12: 0}), ("0", {}), (0, {}),  # what a workflow saved with the old rerender_window loads
])
def test_window_seeds(text, seeds):
    assert remake.parse_window_seeds(text) == seeds


@pytest.mark.parametrize("text", ["2", "900", "2=900", "2:900:3", "0:900", "-2:900", "2:9.5", "window 2:900", "2:", "2:1, 2:2"])
def test_window_seeds_that_make_no_sense(text):
    with pytest.raises(ValueError, match="window_seeds"):
        remake.parse_window_seeds(text)


def test_several_windows_keep_their_own_seeds(sampler):
    sampler()
    assert sampler.seeds() == [42, 43, 44]
    report = sampler(window_seeds="2:900")[2]
    assert sampler.seeds() == [900, 44]                     # window 3 starts from the new window 2
    assert "seed 900" in report and "[cached]" in report and classify(report) == "ok"
    sampler(window_seeds="2:900, 3:901")
    assert sampler.seeds() == [901]                         # window 2 stays as it was
    sampler(window_seeds="3:901, 2:900")
    assert sampler.seeds() == []


def test_a_seed_for_a_window_the_shot_does_not_have(sampler):
    report = sampler(window_seeds="4:900")[2]
    assert "- window_seeds has a seed for window 4, but this shot has 3 windows" in report
    assert classify(report) == "warn"


def test_only_the_first_window_and_then_the_rest(sampler):
    frames, audio, report = sampler(windows_to_render=1, audio=AUDIO)
    assert sampler.seeds() == [42]
    assert frames.shape[0] == 124 and audio["waveform"].shape[-1] == round(124 / 24 * 32000)
    assert report.startswith("1 of 3 windows, 124 of 294 frames (5.2s) at 480x480, swap schedule")
    assert "- the shot stops at frame 123; set windows_to_render to 0 for the rest" in report
    assert classify(report) == "warn"
    frames, audio, report = sampler(windows_to_render=2, audio=AUDIO)
    assert sampler.seeds() == [43] and frames.shape[0] == 209
    frames, audio, report = sampler(audio=AUDIO)
    assert sampler.seeds() == [44] and frames.shape[0] == 294 and audio["waveform"].shape[-1] == round(294 / 24 * 32000)
    assert report.startswith("3 windows, 294 frames (12.2s)") and classify(report) == "ok"


@pytest.mark.parametrize("count", [0, 3, 900])
def test_more_windows_than_the_shot_has_is_all_of_them(sampler, count):
    frames, _, report = sampler(windows_to_render=count)
    assert len(sampler.rendered) == 3 and frames.shape[0] == 294 and "stops at" not in report


def test_padding_never_reaches_the_output(sampler):
    # 300 frames pad to 311 in the last window, which is not part of the first two
    source = torch.zeros(300, 32, 32, 3)
    assert remake.plan_windows(300, 124, 39, 17)[1] > 300
    assert sampler(source=source)[0].shape[0] == 300
    assert sampler(source=source, windows_to_render=2)[0].shape[0] == 209
    assert sampler(source=torch.zeros(100, 32, 32, 3), windows_to_render=1)[0].shape[0] == 100


@pytest.mark.parametrize("prompt, task", [(SWAP, "swap"), (EDIT, "edit")])
def test_the_schedule_follows_the_prompt(sampler, prompt, task):
    report = sampler(prompt=prompt)[2]
    _, used, sigmas = sampler.rendered[0]
    assert used.name == "euler" and sigmas == list(remake.SCHEDULES[task])
    assert "%s schedule" % task in report
    sampler(prompt=prompt)
    assert sampler.rendered == []                           # the default sampler is one object, so the cache holds


def test_connected_sampler_and_sigmas_win(sampler):
    mine = Sampler("mine")
    report = sampler(sampler=mine, sigmas=torch.tensor([1.0, 0.5, 0.0]))[2]
    assert sampler.rendered[0][1:] == (mine, [1.0, 0.5, 0.0]) and "schedule" not in report
    sampler(prompt="no tag at all", sigmas=torch.tensor([1.0, 0.5, 0.0]))
    assert len(sampler.rendered) == 3


def test_included_prompts_pick_their_schedule():
    """Examples 07, 11 and 12 connect no sigmas, so every window of their prompts needs its tag."""
    folder = pathlib.Path(remake.__file__).parent
    for name, task in (("07", "swap"), ("11", "edit"), ("12", "swap")):
        prompt = (folder / ("example_%s.txt" % name)).read_text(encoding="utf-8")
        assert remake.schedule_for(remake.split_prompts(prompt, 3)) == task


@pytest.mark.parametrize("prompt, says", [
    ("summary: The dancer ...", "the prompt's summary doesn't start with"),
    ("\n---\n".join([SWAP, "summary: The dancer ...", SWAP]), "window 2's summary doesn't start with"),
    ("\n---\n".join([SWAP, SWAP, EDIT]), "some windows are written for swap and others for edit"),
])
def test_no_schedule_to_pick_stops_before_rendering(sampler, prompt, says):
    with pytest.raises(ValueError, match="sigmas isn't connected") as e:
        sampler(prompt=prompt)
    assert says in str(e.value) and not sampler.rendered


def test_warnings_show_while_it_renders(sampler):
    sampler(sigmas=torch.tensor(remake.SCHEDULES["edit"]))
    stages = [s for s in sampler.said if s != "starting"]
    assert len(stages) > 4 and all("\n- the prompt is written for swap" in s for s in stages)
    assert all(classify(s) == "warn" for s in stages)
    sampler()
    assert all("\n" not in s for s in sampler.said)


def test_time_left_and_render_times(sampler):
    report = sampler()[2]
    stages = [s for s in sampler.said if s.startswith("window ")]
    assert stages == ["window 1 of 3: rendering frames 0-123",
                      "window 2 of 3: rendering frames 85-208, about 3 min left",
                      "window 3 of 3: rendering frames 170-293, about 2 min left"]
    assert report.count("[rendered in 1:35]") == 3
    sampler(windows_to_render=2, seed=7)                     # only the windows of this run count
    assert [s for s in sampler.said if s.startswith("window 2")] == \
        ["window 2 of 3: rendering frames 85-208, about 2 min left"]
    assert remake.time_left(20) == "less than a minute left"


def graph(lora):
    return {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_fl2va.safetensors"}},
            "2": {"class_type": "LoraLoaderBypassModelOnly", "inputs": {"model": ["1", 0], "lora_name": lora, "strength_model": 1}},
            "3": {"class_type": "MiniMaxH3ProFastSampling", "inputs": {"model": ["2", 0], "speed": "auto"}},
            "9": {"class_type": "LoraLoader", "inputs": {"lora_name": "viggle_remake_edit_comfyui.safetensors"}},
            "4": {"class_type": "MiniMaxH3ProRemakeHoldSampler", "inputs": {"model": ["3", 0], "prompt": ["9", 0]}}}


@pytest.mark.parametrize("name, lora", [
    ("viggle_remake_swap_comfyui.safetensors", "swap"), ("H3\\Viggle_Remake_Edit_comfyui.safetensors", "edit"),
    ("my_renamed.safetensors", None),
])
def test_the_loaded_lora_is_read_from_the_model_wire(name, lora):
    assert remake.remake_lora(types.SimpleNamespace(prompt=graph(name), unique_id="4")) == lora


def test_an_unknown_graph_names_no_lora():
    assert remake.remake_lora(None) is None
    assert remake.remake_lora(types.SimpleNamespace(prompt=None, unique_id=None)) is None
    assert remake.remake_lora(types.SimpleNamespace(prompt=graph("x"), unique_id="77")) is None
    both = graph("viggle_remake_swap_comfyui.safetensors")
    both["1"]["inputs"]["lora_name"] = "viggle_remake_edit_comfyui.safetensors"
    assert remake.remake_lora(types.SimpleNamespace(prompt=both, unique_id="4")) is None


def test_the_other_tasks_lora_is_reported(sampler, monkeypatch):
    hidden = types.SimpleNamespace(prompt=graph("viggle_remake_swap_comfyui.safetensors"), unique_id="4", extra_pnginfo=None)
    monkeypatch.setattr(remake.RemakeHoldSampler, "hidden", hidden, raising=False)
    report = sampler(prompt=EDIT)[2]
    assert "but the swap LoRA is loaded; pick viggle_remake_edit_comfyui.safetensors in Load LoRA" in report
    assert classify(report) == "warn"
    assert "LoRA is loaded" not in sampler(prompt=SWAP)[2]


def test_settings_are_checked_when_run_is_pressed():
    # a connected input has no value yet
    sampler, writer = remake.RemakeHoldSampler.validate_inputs, remake_prompt.RemakePrompt.validate_inputs
    assert sampler("2:900") is True and sampler("") is True and sampler(None) is True
    assert "window_seeds takes a window" in sampler("900")
    assert writer(124, 39, 17) is True and writer(None, 39, 17) is True
    assert "raise overlap_frames" in writer(124, 22, 34)
    # ComfyUI skips its own range check of an input that validate_inputs names
    assert "chunk_frames must be" in writer(1000, 39, 17)


@pytest.mark.parametrize("task", list(remake_prompt.TASKS))
def test_the_writer_always_tags_the_summary(task):
    tag = remake_prompt.TASKS[task]["tag"]
    for summary in ("Snow falls.", tag + " Snow falls.", "[video editing] Snow falls.",
                    "[Video editing + character replacement]  Snow falls."):
        assert remake_prompt.tag_summary({"summary": summary}, task)["summary"] == tag + " Snow falls."
    assert remake_prompt.tag_summary({"summary": ""}, task) == {"summary": ""}  # stays empty, which the report flags
    assert remake_prompt.tag_summary({}, task) == {}
