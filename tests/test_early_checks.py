"""What the nodes catch before a render is spent: settings ComfyUI refuses when Run is pressed, dialogue that can't fit the
clip, and no false alarm about dialogue that a finished prompt replaces."""

import pytest
from test_run_info import classify

from minimax_h3_pro import context_ir, encode, nodes, ref_ir

TURBO = "Hi-res pass: Turbo LoRA, 4 steps"


@pytest.fixture
def loras(monkeypatch):
    monkeypatch.setattr(nodes.folder_paths, "get_filename_list", lambda folder: ["turbo_768p.safetensors"])


def test_turbo_preset_needs_its_lora_when_run_is_pressed(loras):
    check = nodes.H3ProSamplingPreset.validate_inputs
    assert "needs a Turbo LoRA" in check(TURBO, "none")
    assert check(TURBO, "turbo_768p.safetensors") is True
    assert check("Quality: 30 steps", "none") is True
    # a connected input has no value yet
    assert check(None, "none") is True
    assert check(TURBO, None) is True


def test_sampling_preset_still_checks_its_lists(loras):
    """ComfyUI skips its own check of an input that validate_inputs names."""
    check = nodes.H3ProSamplingPreset.validate_inputs
    assert "gone.safetensors isn't in" in check("Quality: 30 steps", "gone.safetensors")
    assert "no preset named" in check("Hi-res pass: Turbo LoRA, 4 steps, denoise 0.3", "none")


@pytest.mark.parametrize("node, audio", [(nodes.H3ProImageToVideo, "drive_audio"), (encode.EncodeFramesAV, "audio")])
def test_audio_needs_its_vae_when_run_is_pressed(node, audio):
    # ComfyUI passes None for a connected input and leaves out one that isn't
    assert "audio_vae" in node.validate_inputs(**{audio: None})
    assert node.validate_inputs(**{audio: None}, audio_vae=None) is True
    assert node.validate_inputs(audio_vae=None) is True
    assert node.validate_inputs() is True


def prompt(line):
    return "integrated_multimodal_description: [Shot 1] She says: <d>%s</d>" % line


def test_dialogue_that_cannot_fit_is_reported():
    long = prompt("[English] " + "well " * 72)
    (warning,) = context_ir.speech_warnings(long, "auto", 5.167)
    assert "72 spoken words" in warning and "22 s" in warning and "5.2 s" in warning
    assert classify("- " + warning) == "warn"
    assert context_ir.speech_warnings(long, "auto", 30) == []
    assert long and warning in context_ir.lint(long, "t2va", 5.167, "auto")
    assert warning in ref_ir.lint(long, 5.167, 0, "auto", None)


@pytest.mark.parametrize("line, seconds, fits", [
    ("[English] Hope is the thing with feathers that perches in the soul, and sings the tune without the words", 6.583, True),
    ("[English] I'm well-known, aren't I?", 1.5, True),         # four words, not eight
    ("[Chinese] 今天天气很好我们一起去公园散步吧", 5.0, True),  # no spaces: counted by character
    ("[Chinese] " + "今天天气很好" * 10, 5.0, False),
    ("[Korean] " + "안녕하세요 " * 10, 5.0, False),
    ("[Hindi] मौसम बहुत अच्छा है चलो पार्क में घूमने चलते हैं", 4.0, True),
    ("[Thai] " + "สวัสดีครับ" * 20, 5.0, True),                 # no spaces and not counted, so no false alarm
])
def test_speech_length_by_language(line, seconds, fits):
    assert (context_ir.speech_warnings(prompt(line), "auto", seconds) == []) is fits


def test_silent_keeps_its_own_warning():
    (warning,) = context_ir.speech_warnings(prompt("well " * 72), "silent", 5)
    assert warning.startswith("sound is silent")


def test_included_prompts_fit_their_clips():
    from minimax_h3_pro import example_prompt
    for name, scene in example_prompt.SCENES.items():
        path = example_prompt.Path(example_prompt.__file__).with_name(
            "example_12_face.txt" if name == "12" else "example_%s.txt" % ("03" if name == "06" else name))
        assert context_ir.speech_warnings(path.read_text(encoding="utf-8"), "auto", scene["length"] / nodes.FPS) == [], name


KNIGHT = ("integrated_multimodal_description: [Shot 1] " + "A knight stands at the counter. " * 40 +
          "He says: <d>[English] Of course. Make it two.</d>\n\noverall_soundscape: Freezer hum.\n\nnon_diegetic_music: N/A")


def report(idea, enhance=True, dialogue="knight: [English] Obviously. I am not a barbarian.", **changed):
    settings = {**dict(sound="effects & ambience, no music", music="", camera="auto", motion="auto"), **changed}
    nodes.ui.PreviewText.reset_mock()
    nodes.H3ProContextIR.execute(idea, 1344, 768, 124, "claude", "claude-sonnet-5-6", "medium", dialogue=dialogue,
                                 enhance=enhance, seed=0, **settings)
    return nodes.ui.PreviewText.call_args.args[0]


def test_a_finished_prompt_ignores_the_dialogue_box():
    text = report(KNIGHT)
    assert classify(text) == "ok", text
    assert "used your finished prompt as written (not used, since only a writer reads them: dialogue)" in text
    text = report(KNIGHT, music="soft piano", camera="static")
    assert "dialogue, music, camera)" in text and classify(text) == "ok", text
    assert "not used" not in report(KNIGHT, dialogue="")


def test_plain_text_with_enhance_off_still_reports_missing_dialogue():
    text = report("A knight stands at the counter.", enhance=False)
    assert classify(text) == "error" and "isn't in your text" in text
