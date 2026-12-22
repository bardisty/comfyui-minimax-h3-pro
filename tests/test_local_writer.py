"""The local prompt writer: its prompts are kept like Claude's, so a rerun or a restart doesn't load the LLM again, and a
reply that isn't a whole prompt stops the run instead of rendering from it."""

import sys
import types

import pytest
import torch
from test_run_info import classify

from minimax_h3_pro import guides, image_prompt, nodes, ref_ir, remake_prompt

LOCAL = nodes.PROVIDERS[1]
PROMPT = ("integrated_multimodal_description: [Shot 1] A baker lifts a tray.\n\noverall_soundscape: Oven hum.\n\n"
          "non_diegetic_music: N/A")
SECTIONS = "\n\n".join("%s:\n%s text" % (f, f) for f in ref_ir.FIELDS)
REFUSAL = "I'm sorry, I can't help with that."


@pytest.fixture
def llm(tmp_path, monkeypatch):
    """A local LLM that answers with `reply`; `calls` counts how often it was asked."""
    state = types.SimpleNamespace(reply=PROMPT, calls=0, seeds=[], asked=None)

    def generate(**kwargs):
        state.calls += 1
        state.asked = kwargs["prompt"]
        state.seeds.append(kwargs["sampling_mode"].get("seed"))
        reply = state.reply(state.calls) if callable(state.reply) else state.reply
        return types.SimpleNamespace(args=(reply,))

    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_textgen",
                        types.SimpleNamespace(TextGenerateV2=types.SimpleNamespace(execute=generate)))
    monkeypatch.setattr(nodes, "_prompt_dir", lambda: str(tmp_path))
    monkeypatch.setattr(nodes, "_PROMPTS", {})
    monkeypatch.setattr(guides, "load_image_pe", lambda name: "instructions {}")
    return state


def queued(monkeypatch, node, clip_name="qwen3vl_8b.safetensors"):
    """Queue `node` as node 7 with a CLIPLoader on llm, as ComfyUI hands it over in the hidden inputs."""
    graph = {"5": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "stable_diffusion"}},
             "7": {"class_type": "writer", "inputs": {"llm": ["5", 0], "idea": "a baker"}}}
    monkeypatch.setattr(node, "hidden", types.SimpleNamespace(unique_id="7", prompt=graph, extra_pnginfo=None), raising=False)


def context_ir_inputs(**changed):
    return {**dict(idea="a baker", width=1344, height=768, length=124, provider=LOCAL, claude_model="claude-sonnet-5-6",
                   claude_effort="medium", sound="auto", music="", camera="auto", motion="auto", dialogue="", enhance=True,
                   seed=7, temperature=0.6, max_tokens=1400), **changed}


def image_inputs(**changed):
    return {**dict(idea="a baker", aspect_ratio="16:9", megapixels=4.0, hires_scale=2.0, provider=LOCAL,
                   claude_model="claude-sonnet-5-6", claude_effort="medium", enhance=True, seed=7, temperature=1.0,
                   max_tokens=4096), **changed}


SOURCE, PAINTED = torch.rand(200, 16, 24, 3), torch.rand(1, 16, 24, 3)


def remake_inputs(**changed):
    return {**dict(idea="she becomes a sailor", task=list(remake_prompt.TASKS)[0], source=SOURCE, ref_1=PAINTED, pins="72",
                   chunk_frames=124, overlap_frames=39, hold_frames=17, provider=LOCAL, claude_model="claude-sonnet-5-6",
                   claude_effort="medium", soundtrack="", seed=7, temperature=0.6, max_tokens=3000), **changed}


WRITERS = [
    (nodes.H3ProContextIR, context_ir_inputs, PROMPT, 1),
    (image_prompt.H3ProImagePrompt, image_inputs, '{"expanded_caption": "A baker.", "aspect_ratio": "16:9"}', 1),
    (remake_prompt.RemakePrompt, remake_inputs, SECTIONS, 2),
]


@pytest.mark.parametrize("node, inputs, reply, writes", WRITERS, ids=["context_ir", "image", "remake"])
def test_a_written_prompt_is_reused_without_the_llm(node, inputs, reply, writes, llm, monkeypatch):
    llm.reply = reply
    queued(monkeypatch, node)
    assert node.check_lazy_status(**inputs(), llm=None) == ["llm"]
    node.execute(**inputs(), llm=object())
    assert llm.calls == writes
    monkeypatch.setattr(nodes, "_PROMPTS", {})  # as after a restart
    assert node.check_lazy_status(**inputs(), llm=None) == []
    node.execute(**inputs(), llm=None)
    assert llm.calls == writes
    # Claude's settings are hidden for a local writer, so they don't count; anything that the LLM sees does
    assert node.check_lazy_status(**inputs(claude_effort="max"), llm=None) == []
    for changed in ({"seed": 8}, {"idea": "a sailor"}, {"temperature": 0.1}, {"max_tokens": 2048}):
        assert node.check_lazy_status(**inputs(**changed), llm=None) == ["llm"], changed
    queued(monkeypatch, node, clip_name="another.safetensors")
    assert node.check_lazy_status(**inputs(), llm=None) == ["llm"]


@pytest.mark.parametrize("node, inputs, reply, writes", WRITERS, ids=["context_ir", "image", "remake"])
def test_nothing_is_kept_for_an_llm_the_node_cannot_name(node, inputs, reply, writes, llm, monkeypatch):
    llm.reply = reply
    monkeypatch.setattr(node, "hidden", None, raising=False)
    node.execute(**inputs(), llm=object())
    node.execute(**inputs(), llm=object())
    assert llm.calls == 2 * writes


def test_references_are_part_of_the_kept_prompt(llm, monkeypatch):
    llm.reply = SECTIONS
    first, maya, other = (torch.full((1, 8, 8, 3), v) for v in (0.1, 0.5, 0.9))
    queued(monkeypatch, nodes.H3ProContextIR)
    inputs = context_ir_inputs(first_frame=first)
    nodes.H3ProContextIR.execute(**inputs, llm=object(), character_refs={"picture_2": maya})

    def lazy(ref):  # ComfyUI gives check_lazy_status each reference with its slot's full name
        return nodes.H3ProContextIR.check_lazy_status(
            **inputs, llm=None, character_refs={"picture_2": (ref, "character_refs.picture_2")})

    assert lazy(maya) == []
    assert lazy(other) == ["llm"]


@pytest.mark.parametrize("empty", [(None, "character_refs"), ({}, "character_refs"), {}, None])
def test_no_references_reach_check_lazy_status_as_a_tuple(empty, llm, monkeypatch):
    queued(monkeypatch, nodes.H3ProContextIR)
    assert nodes.H3ProContextIR.check_lazy_status(**context_ir_inputs(), llm=None, character_refs=empty) == ["llm"]
    nodes.H3ProContextIR.execute(**context_ir_inputs(), llm=object())
    assert nodes.H3ProContextIR.check_lazy_status(**context_ir_inputs(), llm=None, character_refs=empty) == []


@pytest.mark.parametrize("reply, missing", [
    (REFUSAL, "integrated_multimodal_description, overall_soundscape"),
    ("integrated_multimodal_description: [Shot 1] A baker lifts a", "overall_soundscape"),
    ("integrated_multimodal_description:\noverall_soundscape: Oven hum.", "integrated_multimodal_description"),
    ("", "integrated_multimodal_description"),
])
def test_an_incomplete_reply_stops_the_run(reply, missing, llm, monkeypatch):
    llm.reply = reply
    queued(monkeypatch, nodes.H3ProContextIR)
    with pytest.raises(RuntimeError, match="isn't a complete prompt") as error:
        nodes.H3ProContextIR.execute(**context_ir_inputs(), llm=object())
    assert missing in str(error.value) and "max_tokens" in str(error.value)
    assert " ".join(reply.split())[:40] in str(error.value)
    assert nodes.H3ProContextIR.check_lazy_status(**context_ir_inputs(), llm=None) == ["llm"]  # not kept


LINES = "worker: [English] Want rainbow sprinkles?\nknight: [English] Obviously."
SILENT = PROMPT.replace("A baker lifts a tray.", "Her eyes widen before she speaks. The knight answers in a low murmur.")
HALF = PROMPT.replace("A baker lifts a tray.", "She says: <d>[English] Want rainbow sprinkles?</d> The knight nods.")


@pytest.mark.parametrize("reply, references", [
    (SILENT, {}), (SECTIONS, {"first_frame": torch.zeros(1, 8, 8, 3), "character_refs": {"picture_2": torch.zeros(1, 8, 8, 3)}}),
], ids=["base", "references"])
def test_a_reply_without_any_of_the_dialogue_stops_the_run(reply, references, llm, monkeypatch):
    llm.reply = reply
    queued(monkeypatch, nodes.H3ProContextIR)
    with pytest.raises(RuntimeError, match="left out all of your dialogue.*Change seed"):
        nodes.H3ProContextIR.execute(**context_ir_inputs(dialogue=LINES), **references, llm=object())
    assert nodes._PROMPTS == {}  # not kept, so the same seed asks again
    nodes.H3ProContextIR.execute(**context_ir_inputs(), **references, llm=object())  # no dialogue asked for: fine


QUOTED = PROMPT.replace("A baker lifts a tray.", "She asks: “Want rainbow sprinkles?” He says, \"Obviously.\" He nods.")


@pytest.mark.parametrize("reply, references, name", [
    (QUOTED, {}, "integrated_multimodal_description"),
    (SECTIONS.replace("detailed_description text", "She asks: “Want rainbow sprinkles?” He says, \"Obviously.\""),
     {"first_frame": torch.zeros(1, 8, 8, 3), "character_refs": {"picture_2": torch.zeros(1, 8, 8, 3)}}, "detailed_description"),
], ids=["base", "references"])
def test_quoted_dialogue_gets_its_speech_tags(reply, references, name, llm, monkeypatch):
    """H3 speaks what is in <d>...</d>; plain quotes mark text in the picture."""
    llm.reply = reply
    queued(monkeypatch, nodes.H3ProContextIR)
    nodes.ui.PreviewText.reset_mock()
    nodes.H3ProContextIR.execute(**context_ir_inputs(dialogue=LINES), **references, llm=object())
    (fields, _), = nodes._PROMPTS.values()
    assert "asks: <d>[English] Want rainbow sprinkles?</d> He says, <d>[English] Obviously.</d>" in fields[name]
    report = nodes.ui.PreviewText.call_args.args[0]
    assert "added the speech tags that the LLM left out of 2 dialogue lines" in report and "- dialogue line" not in report


def test_dialogue_in_an_unclear_language_stops_before_the_llm_loads(llm, monkeypatch):
    queued(monkeypatch, nodes.H3ProContextIR)
    inputs = context_ir_inputs(dialogue="worker: Rainbow sprinkles?\nknight: Obviously.")
    advice = r"language of dialogue line 1\. .*such as: worker: \[English\] Rainbow sprinkles\?"
    with pytest.raises(ValueError, match=advice):
        nodes.H3ProContextIR.check_lazy_status(**inputs, llm=None)
    with pytest.raises(ValueError, match=advice):
        nodes.H3ProContextIR.execute(**inputs, llm=object())
    assert llm.calls == 0
    nodes.H3ProContextIR.execute(**{**inputs, "enhance": False}, llm=None)  # nothing is written, so nothing to ask


def test_untagged_dialogue_that_cannot_be_repaired_stops_the_run(llm, monkeypatch):
    llm.reply = PROMPT.replace("A baker lifts a tray.", "She asks for Want rainbow sprinkles? He says Obviously. loudly.")
    queued(monkeypatch, nodes.H3ProContextIR)
    with pytest.raises(RuntimeError, match="without H3's speech tags in 3 tries"):
        nodes.H3ProContextIR.execute(**context_ir_inputs(dialogue=LINES), llm=object())


@pytest.mark.parametrize("dialogue, languages", [
    ("The man, softly: We'll see the harbor lights tonight.", ["English"]),       # Examples 01 and 02
    ("It’s melting!", ["English"]),                                                 # a curly apostrophe
    ("worker: Is that all?\nknight: Obviously.", ["English", "English"]),           # follows the other line
    ("knight: [French] Oui.\nqueen: Bon.", ["French", "French"]),
    ("a: [French] Oui.\nb: Do you know him?\nc: Hm.", ["French", "English", ""]),   # two languages: no guess
    ("Obviously.", [""]), ("De tout mon amour.", [""]), ("Ich will das nicht.", [""]), ("Vieni qui, amore.", [""]),
    ("今天天气很好", [""]), ("", []),
])
def test_languages_are_named_only_when_clear(dialogue, languages):
    from minimax_h3_pro import context_ir
    assert [x["language"] for x in context_ir.name_languages(context_ir.parse_dialogue(dialogue))] == languages


def test_every_example_works_with_the_local_writer():
    import json
    import pathlib
    for path in sorted(pathlib.Path(nodes.__file__).parents[1].glob("example_workflows/*.json")):
        for node in json.loads(path.read_text(encoding="utf-8"))["nodes"]:
            if node["type"] == "MiniMaxH3ProContextIR":
                assert all(x["language"] for x in nodes._local_lines(node["widgets_values_named"]["dialogue"])), path.name


def test_tag_speech_leaves_everything_else_alone():
    from minimax_h3_pro import context_ir
    lines = context_ir.parse_dialogue("girl: [English] It's melting!\nboy: [French] Oui.")
    text = "A sign reads “OPEN”. She says: ‘It’s melting!’ He says: <d>[French] Oui.</d>"
    fixed = "A sign reads “OPEN”. She says: <d>[English] It's melting!</d> He says: <d>[French] Oui.</d>"
    assert context_ir.tag_speech(text, lines) == (fixed, 1)
    assert context_ir.tag_speech(fixed, lines) == (fixed, 0)
    lights = context_ir.parse_dialogue("[English] We'll see the lights tonight.")
    for end in (",”", "”", ".”", "\""):
        assert context_ir.tag_speech("He says: “We’ll see the lights tonight%s softly." % end, lights) == (
            "He says: <d>[English] We'll see the lights tonight.</d> softly.", 1)
    (warning, _) = context_ir.dialogue_warnings("“It's melting!”", lines)
    assert "line 1 isn't marked as speech" in warning and classify("- " + warning) == "error"


def test_some_missing_dialogue_goes_on_and_says_what_to_do(llm, monkeypatch):
    llm.reply = HALF
    queued(monkeypatch, nodes.H3ProContextIR)
    nodes.ui.PreviewText.reset_mock()
    nodes.H3ProContextIR.execute(**context_ir_inputs(dialogue=LINES), llm=object())
    report = nodes.ui.PreviewText.call_args.args[0]
    assert "- dialogue line 2 is missing or reworded: Obviously." in report and "dialogue line 1" not in report
    assert "change seed for a new prompt, or paste" in report  # nothing about Claude's price
    assert classify(report) == "error"
    llm.reply = HALF.replace("The knight nods.", "He says: <d>[English] Obviously.</d>")
    nodes.H3ProContextIR.execute(**context_ir_inputs(dialogue=LINES, seed=8), llm=object())
    assert "change seed" not in nodes.ui.PreviewText.call_args.args[0]


BOTH = HALF.replace("The knight nods.", "He says: <d>[English] Obviously.</d>")
REFERENCES = {"first_frame": torch.zeros(1, 8, 8, 3), "character_refs": {"picture_2": torch.zeros(1, 8, 8, 3)}}


def report_of(run):
    nodes.ui.PreviewText.reset_mock()
    run()
    return nodes.ui.PreviewText.call_args.args[0]


def test_dialogue_left_out_is_asked_for_again(llm, monkeypatch):
    llm.reply = lambda call: [PROMPT, HALF, BOTH][call - 1]
    queued(monkeypatch, nodes.H3ProContextIR)
    stages = []
    monkeypatch.setattr(nodes.progress, "say", lambda node, text: stages.append(text))
    run = lambda: nodes.H3ProContextIR.execute(**context_ir_inputs(dialogue=LINES), llm=object())
    report = report_of(run)
    assert llm.seeds == [7, 8, 9]
    assert "local LLM, 3 tries to get the dialogue right" in report and "- dialogue line" not in report
    assert stages[-2:] == ["writing the prompt with the local LLM, try %d of 3 to get the dialogue right" % n for n in (2, 3)]
    run()                                                  # kept under the seed on the node, so a rerun asks nothing
    assert llm.calls == 3


def test_the_reply_with_the_most_dialogue_counts(llm, monkeypatch):
    llm.reply = lambda call: [PROMPT, HALF, PROMPT][call - 1]
    queued(monkeypatch, nodes.H3ProContextIR)
    report = report_of(lambda: nodes.H3ProContextIR.execute(**context_ir_inputs(dialogue=LINES), llm=object()))
    assert llm.calls == 3 and "- dialogue line 2 is missing" in report and "dialogue line 1" not in report


def test_dialogue_in_the_wrong_order_is_asked_for_again(llm, monkeypatch):
    swapped = PROMPT.replace("A baker lifts a tray.", "<d>[English] Obviously.</d> <d>[English] Want rainbow sprinkles?</d>")
    llm.reply = lambda call: BOTH if call == 2 else swapped
    queued(monkeypatch, nodes.H3ProContextIR)
    inputs = context_ir_inputs(dialogue=LINES)
    assert "2 tries to get the dialogue right" in report_of(lambda: nodes.H3ProContextIR.execute(**inputs, llm=object()))
    llm.reply = swapped  # every time: the scene still speaks, so it goes on and says so
    report = report_of(lambda: nodes.H3ProContextIR.execute(**{**inputs, "seed": 90}, llm=object()))
    assert "- dialogue lines are spoken in another order than yours" in report and "change seed for a new prompt" in report


def test_a_line_said_twice_is_in_order():
    from minimax_h3_pro import context_ir
    lines = context_ir.parse_dialogue("a: [English] No.\nb: [English] Yes.\na: [English] No.")
    say = lambda *words: " ".join("<d>[English] %s</d>" % w for w in words)
    assert context_ir.dialogue_warnings(say("No.", "Yes.", "No."), lines) == []
    assert context_ir.dialogue_warnings(say("Yes.", "No.", "No."), lines) != []


def test_an_incomplete_second_reply_keeps_the_first(llm, monkeypatch):
    llm.reply = lambda call: HALF if call == 1 else REFUSAL
    queued(monkeypatch, nodes.H3ProContextIR)
    report = report_of(lambda: nodes.H3ProContextIR.execute(**context_ir_inputs(dialogue=LINES), llm=object()))
    assert llm.calls == 3 and "- dialogue line 2 is missing" in report


@pytest.mark.parametrize("changed, calls", [({}, 3), ({"temperature": 0.0}, 1)])  # greedy decoding repeats itself
def test_giving_up_says_how_often_it_tried(changed, calls, llm, monkeypatch):
    queued(monkeypatch, nodes.H3ProContextIR)
    with pytest.raises(RuntimeError, match="left out all of your dialogue%s, so" % (" in 3 tries" if calls == 3 else "")):
        nodes.H3ProContextIR.execute(**context_ir_inputs(dialogue=LINES, **changed), llm=object())
    assert llm.calls == calls


def test_references_retry_too(llm, monkeypatch):
    spoken = SECTIONS.replace("detailed_description text", "<d>[English] Want rainbow sprinkles?</d> <d>[English] Obviously.</d>")
    llm.reply = lambda call: spoken if call == 2 else SECTIONS
    queued(monkeypatch, nodes.H3ProContextIR)
    report = report_of(lambda: nodes.H3ProContextIR.execute(**context_ir_inputs(dialogue=LINES), **REFERENCES, llm=object()))
    assert llm.seeds == [7, 8] and "2 tries to get the dialogue right" in report


@pytest.mark.parametrize("references", [{}, REFERENCES], ids=["base", "references"])
def test_the_dialogue_comes_last_and_ready_to_copy(references, llm, monkeypatch):
    llm.reply = SECTIONS if references else PROMPT
    queued(monkeypatch, nodes.H3ProContextIR)
    with pytest.raises(RuntimeError, match="left out all"):
        nodes.H3ProContextIR.execute(**context_ir_inputs(dialogue=LINES, reference_notes="Picture 2 is him."), **references,
                                     llm=object())
    *_, rule, first, second = llm.asked.split("\n")
    assert rule.startswith("Dialogue: people speak in this video. The description must contain both of these lines")
    assert first.endswith("<d>[English] Want rainbow sprinkles?</d>") and second.endswith("<d>[English] Obviously.</d>")
    assert llm.asked.count("Want rainbow sprinkles?") == 1


def test_lines_to_copy():
    from minimax_h3_pro import context_ir

    def rows(dialogue):
        return context_ir.lines_to_copy(context_ir.name_languages(context_ir.parse_dialogue(dialogue))).split("\n")
    rule, row = rows("The man, softly: We'll see the harbor lights tonight.")
    assert "this line, copied" in rule and row == "The man, softly: <d>[English] We'll see the harbor lights tonight.</d>"
    rule, *spoken = rows("knight: [English] No.\n[French] Oui.\nknight: [English] Fine.")
    assert "all 3 of these lines" in rule
    assert spoken == ["The knight: <d>[English] No.</d>", "A speaker of your choice: <d>[French] Oui.</d>",
                      "The knight: <d>[English] Fine.</d>"]


def test_claude_gets_the_same_request_as_before():
    """Its prompts are kept by the request, so any change would charge for new ones."""
    from minimax_h3_pro import context_ir
    lines = context_ir.parse_dialogue(LINES)
    base = context_ir.user_message("A parlor.", "t2va", 5, 124, 1344, 768, lines=lines, structured=True)
    refs = ref_ir.user_message("A parlor.", 5, 124, 1344, 768, 1, "", "auto", "", "auto", "auto", lines)
    for request in (base, refs):
        assert request.endswith("\nUser idea: A parlor.") and "ready" not in request
        assert "Dialogue: these lines are spoken, in this order, each exactly as written inside <d>[Language] ...</d>" in request


def test_a_curled_apostrophe_is_not_a_changed_line():
    from minimax_h3_pro import context_ir
    lines = context_ir.parse_dialogue("[English] It's melting!")
    assert context_ir.dialogue_warnings("She says: <d>[English] It’s melting!</d>", lines) == []


def test_a_reply_without_music_is_complete(llm, monkeypatch):
    llm.reply = "integrated_multimodal_description: [Shot 1] A baker.\noverall_soundscape: Oven hum."
    queued(monkeypatch, nodes.H3ProContextIR)
    nodes.H3ProContextIR.execute(**context_ir_inputs(), llm=object())


def test_an_incomplete_reply_stops_a_reference_prompt(llm, monkeypatch):
    llm.reply = REFUSAL
    queued(monkeypatch, nodes.H3ProContextIR)
    with pytest.raises(RuntimeError, match="subject_definitions.*can't help"):
        nodes.H3ProContextIR.execute(**context_ir_inputs(first_frame=PAINTED), llm=object(),
                                     character_refs={"picture_2": PAINTED})


def test_remake_names_the_window_and_keeps_the_ones_before_it(llm, monkeypatch):
    llm.reply = lambda call: SECTIONS if call != 2 else SECTIONS.split("detailed_description")[0]
    queued(monkeypatch, remake_prompt.RemakePrompt)
    with pytest.raises(RuntimeError, match="window 2.*detailed_description, overall_soundscape"):
        remake_prompt.RemakePrompt.execute(**remake_inputs(), llm=object())
    remake_prompt.RemakePrompt.execute(**remake_inputs(), llm=object())
    assert llm.calls == 3  # window 1 came from the first run
