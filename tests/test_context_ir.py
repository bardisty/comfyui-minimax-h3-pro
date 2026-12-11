from minimax_h3_pro import context_ir


def _filler_words(count):
    return " ".join("frame" for _ in range(count))


def test_task_mode_and_prompt_mode():
    assert context_ir.task_mode(True, True) == "fl2va"
    assert context_ir.task_mode(True, False) == "i2va"
    assert context_ir.task_mode(False, True) == "l2va"
    assert context_ir.task_mode(False, False) == "t2va"

    assert context_ir.prompt_mode(context_ir.I2VA_LINE + "\n\nintegrated_multimodal_description: [Shot 1] hi") == "i2va"
    assert context_ir.prompt_mode(context_ir.alignment_line("fl2va", 5.167, shot=2) + "\n\nbody") == "fl2va"
    assert context_ir.prompt_mode(context_ir.alignment_line("l2va", 5.167, shot=1) + "\n\nbody") == "l2va"
    assert context_ir.prompt_mode("integrated_multimodal_description: [Shot 1] hi") == "t2va"
    assert context_ir.prompt_mode("just a plain idea") is None


def test_strip_wrapping_and_parse_fields():
    raw = (
        "Here is the prompt:\n```text\n"
        + context_ir.I2VA_LINE
        + "\n\nintegrated_multimodal_description:\n[Shot 1] A baker slides croissants.\n\n"
        "overall_soundscape: Rain taps on the window.\n\n"
        "non_diegetic_music: N/A\n```"
    )
    fields = context_ir.parse_fields(raw)
    assert fields["integrated_multimodal_description"] == "[Shot 1] A baker slides croissants."
    assert fields["overall_soundscape"] == "Rain taps on the window."
    assert fields["non_diegetic_music"] == "N/A"


def test_parse_dialogue():
    lines = context_ir.parse_dialogue(
        'girl: "Look, it\'s melting!"\n'
        "[french] De tout mon amour.\n"
        'man: [English] "Time: 12:00"\n'
        "\n"
        "Just words."
    )
    assert lines == [
        {"n": 1, "speaker": "girl", "language": None, "text": "Look, it's melting!"},
        {"n": 2, "speaker": None, "language": "French", "text": "De tout mon amour."},
        {"n": 3, "speaker": "man", "language": "English", "text": "Time: 12:00"},
        {"n": 4, "speaker": None, "language": None, "text": "Just words."},
    ]


def test_enforce_sound_modes():
    fields = {
        "integrated_multimodal_description": "[Shot 1] Test.",
        "overall_soundscape": "Ocean breeze.",
        "non_diegetic_music": "Soft piano.",
    }
    no_music = context_ir.enforce_sound(fields, "effects & ambience, no music")
    assert no_music["overall_soundscape"] == "Ocean breeze."
    assert no_music["non_diegetic_music"] == "N/A"

    music_only = context_ir.enforce_sound(fields, "music only")
    assert music_only["overall_soundscape"] == "N/A"
    assert music_only["non_diegetic_music"] == "Soft piano."

    silent = context_ir.enforce_sound(fields, "silent")
    assert silent["overall_soundscape"] == "N/A"
    assert silent["non_diegetic_music"] == "N/A"


def test_negatives_skips_spoken_and_quoted_text():
    text = (
        '[Shot 1] The sign reads "Do not enter" and she says <d>[English] I will never leave.</d> '
        "The camera holds a static shot."
    )
    assert context_ir.negatives(text) == []

    bad = "[Shot 1] The camera does not move and avoids shaking."
    hits = context_ir.negatives(bad)
    assert hits


def test_assemble_and_lint_clean_prompt():
    desc = (
        "[Shot 1] Live-action scene starting from <Picture 1>. "
        + _filler_words(260)
        + ' The keeper (S1) says: <d>[English] She has never gone dark.</d>'
    )
    prompt = context_ir.assemble(
        {"integrated_multimodal_description": desc, "overall_soundscape": "Waves wash on the rocks.", "non_diegetic_music": "N/A"},
        mode="i2va",
        seconds=5.167,
    )
    assert prompt.startswith(context_ir.I2VA_LINE)
    lines = context_ir.parse_dialogue("keeper: She has never gone dark.")
    assert context_ir.lint(prompt, "i2va", 5.167, "effects & ambience, no music", lines) == []


def test_lint_catches_common_errors():
    desc = (
        "[Shot 1] Short clip with piano and no movement. "
        "[Shot 2] At 00:06.000, the camera cuts to a close-up. "
        "[Shot 3] At 00:05.000, the camera cuts back."
    )
    prompt = context_ir.assemble(
        {"integrated_multimodal_description": desc, "overall_soundscape": "Soft footsteps.", "non_diegetic_music": "N/A"},
        mode="i2va",
        seconds=5.167,
    )
    lines = context_ir.parse_dialogue("Missing spoken line.")
    warnings = context_ir.lint(prompt, "i2va", 5.167, "effects & ambience, no music", lines)
    joined = "\n".join(warnings)
    assert "past the video's" in joined
    assert "does not increase" in joined
    assert "negative phrasing" in joined
    assert "never refers to Picture 1" in joined
    assert "music is off" in joined
    assert "dialogue line 1 is missing" in joined


def test_lint_flags_speech_in_silent_mode():
    prompt = context_ir.assemble(
        {
            "integrated_multimodal_description": "[Shot 1] " + _filler_words(200) + " <d>[English] Hello.</d>",
            "overall_soundscape": "N/A",
            "non_diegetic_music": "N/A",
        },
        mode="t2va",
        seconds=5.167,
    )
    warnings = context_ir.lint(prompt, "t2va", 5.167, "silent", None)
    assert any("sound is silent" in w for w in warnings)


def test_fl2va_alignment_uses_last_shot():
    prompt = context_ir.assemble(
        {
            "integrated_multimodal_description": "[Shot 1] Start on Picture 1. [Shot 2] At 00:02.500, cut to Picture 2.",
            "overall_soundscape": "Street hum.",
            "non_diegetic_music": "N/A",
        },
        mode="fl2va",
        seconds=5.167,
    )
    assert "Picture 2 (from Shot 2) aligns with the 5.17-second mark" in prompt


def test_format_prompt_wraps_plain_text():
    out = context_ir.format_prompt("A quiet harbor at sunrise.", "t2va", 5.167)
    assert out == "integrated_multimodal_description: [Shot 1] A quiet harbor at sunrise."
