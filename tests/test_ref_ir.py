from minimax_h3_pro import context_ir, ref_ir


def _valid_ref_fields():
    return {
        "subject_definitions": (
            "<Picture 1> is the first frame of [Shot 1], showing the couple on the deck.\n"
            "<Subject 1> is the woman in <Picture 1>, <Picture 2> and <Picture 3>, wearing a cloche hat."
        ),
        "summary": "[keyframe completion + reference generation] Starting from <Picture 1>, <Subject 1> smiles.",
        "retention_analysis": (
            "<Picture 1> ([Shot 1] first frame): fully_preserved - opening composition.\n"
            "<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - face and hat."
        ),
        "detailed_description": (
            "Vintage monochrome film. [Shot 1] The shot begins from <Picture 1>. "
            + " ".join("detail" for _ in range(320))
            + " [Shot 2] At 00:03.000, the camera cuts to <Subject 1> smiling softly."
        ),
        "overall_soundscape": "Ocean breeze and distant footsteps on the wooden deck.",
        "non_diegetic_music": "N/A",
    }


def test_assemble_and_parse_roundtrip():
    fields = _valid_ref_fields()
    prompt = ref_ir.assemble(fields)
    parsed = ref_ir.parse_fields(prompt)
    assert parsed == fields
    assert ref_ir.lint(prompt, seconds=6.5, n_refs=2, sound="effects & ambience, no music", lines=None) == []


def test_lint_catches_ref_issues():
    fields = _valid_ref_fields()
    fields["subject_definitions"] = "<Subject 1> is the woman in <Picture 2>."
    fields["summary"] = "Wrong prefix."
    fields["retention_analysis"] = "<Subject 1>: kept_mostly - invalid marker."
    fields["detailed_description"] = "[Shot 1] Short clip with piano and without motion. [Shot 2] At 00:08.000, cut."
    prompt = ref_ir.assemble(fields)

    lines = context_ir.parse_dialogue("Missing line.")
    warnings = ref_ir.lint(prompt, seconds=6.5, n_refs=2, sound="effects & ambience, no music", lines=lines)
    joined = "\n".join(warnings)
    assert "<Picture 1> as the first frame" in joined
    assert "<Picture 3> is never cited" in joined
    assert "[keyframe completion + reference generation]" in joined
    assert "without a valid marker" in joined
    assert "never starts from <Picture 1>" in joined
    assert "out of order or past" in joined
    assert "negative phrasing" in joined
    assert "music is off" in joined
    assert "dialogue line 1 is missing" in joined


def test_user_message_lists_refs_and_notes():
    msg = ref_ir.user_message(
        idea="Cut to close-up.",
        seconds=6.583,
        frames=158,
        width=960,
        height=768,
        n_refs=2,
        notes="<Picture 2> and <Picture 3>: woman",
        sound="effects & ambience, no music",
        music_hint="",
        camera="auto",
        motion="natural",
        lines=None,
    )
    assert "<Picture 2>, <Picture 3> are identity references" in msg
    assert "detailed_description must be 350-550 words." in msg
    assert "Reference notes from the user (who is who): <Picture 2> and <Picture 3>: woman" in msg

    msg_zero = ref_ir.user_message(
        idea="Hold shot.",
        seconds=5.167,
        frames=124,
        width=960,
        height=768,
        n_refs=0,
        notes="",
        sound="silent",
        music_hint="",
        camera="static",
        motion="subtle",
        lines=None,
    )
    assert "only reference for every character" in msg_zero
