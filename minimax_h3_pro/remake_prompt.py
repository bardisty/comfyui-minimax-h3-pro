"""Remake Prompt: writes Viggle Remake's six-section prompt for every window of a long shot.

Remake's timestamps count from each window's start, so a shot in three windows needs three prompts, which nobody wants
to write by hand. This node plans the windows the same way Remake Chunked Sampler does, and for each one shows Claude
(or a local vision LLM) the painted pictures and a contact sheet of the window's frames, with the detected cuts, and
asks for that window's prompt. It also owns the window settings and the pins and hands them to the sampler, so the two
always agree.

The rules follow Viggle's prompt guide and prompt writer (PROMPTING.md and mcp/viggle_remake_mcp/ in
https://huggingface.co/Viggle/Viggle-Remake), and the two format examples below are Viggle's (mcp/viggle_remake_mcp/
data/example_prompt.txt and example_edit_prompt.txt; Copyright Viggle; licensed under the Apache License 2.0, see
licenses/Apache-2.0.txt).
"""

import re
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

import comfy.model_management
from comfy_api.latest import io, ui
from comfy_execution.graph import ExecutionBlocker

from . import example_prompt, progress, ref_ir, remake

CATEGORY = "MiniMax H3 Pro"
FPS = remake.FPS
TASKS = {
    "swap (people)": {"tag": remake.TASK_TAGS["swap"], "short": "swap"},
    "edit (objects, setting, weather, light)": {"tag": remake.TASK_TAGS["edit"], "short": "edit"},
}
SHEET_STEP = 12          # a contact-sheet tile every 0.5 s, as Viggle's writer uses
SEPARATOR = "\n---\n"
_TIME_RE = re.compile(r"\b(\d{2}):(\d{2}\.\d{3})\b")
_DIM_RE = re.compile(r"\bdim(ly)?\b", re.IGNORECASE)
_SPOKEN_RE = re.compile(r"<d>.*?</d>", re.DOTALL)
_TAG_RE = re.compile(r"^\[video editing[^\]]*\]\s*", re.IGNORECASE)
# the default of a lazy input that isn't connected: ComfyUI leaves an unconnected input out of check_lazy_status and
# passes None for a connected one that hasn't run yet, so only a connected input is worth asking for
_UNSET = object()
TO_ASCII = str.maketrans({"—": "-", "–": "-", "‑": "-", "−": "-", "‘": "'", "’": "'",
                          "“": '"', "”": '"', "…": "...", "×": "x", " ": " ", "→": "->"})

INTRO = """You write prompts for Viggle Remake, a video-editing model on MiniMax H3. It re-renders a source clip, <Video 1>: the clip supplies the motion, camera, framing, timing and everything the prompt keeps; painted frames of the target video, <Picture 1> to <Picture 4>, supply the new look. It reads a six-section prompt literally, and every word becomes conditioning. You write the prompt for one render window of a longer shot: its timestamps count from the window's first frame."""

RULES = """Rules:
- Describe the TARGET video as it plays, in present tense. Never write edit instructions ("replace", "change", "make"), except the one "He/She replaces ..." line in subject_definitions.
- subject_definitions: "<Video 1> is the source video for the editing task: <one line on what this window shows>." Then one line placing every picture ("<Picture 1> is a frame of the target video, from [Shot 1]." or, for a picture pinned outside this window, "<Picture 2> is a frame of the same continuous shot, outside this window, showing <Subject 1>."). Then one <Subject N> per changed character or thing, never one subject for a group, bound to every picture that shows it, described closely enough from the pictures (face, hair, build, every garment with colors and materials) to tell it apart from everyone similar in frame. Swap: end each person's line with "She replaces <the source person, as the contact sheet shows them> in <Video 1>." Edit: define the changed setting or object as subjects too (the old one and the new one).
- summary: one paragraph starting with the task tag the user message gives, saying what becomes what and that the shots, cuts, camera, motion and timing of <Video 1> are kept.
- retention_analysis: one line per label. "<Video 1> (source video editing): fully_preserved - ..." naming the shots and the cut times (window time), the camera framing and movement, the background, the unchanged people and the motion and timing of every performance. Each picture: "<Picture N> (appears in [Shot K]): reference - a frame of the target video. ... are taken from <Picture N>." (a picture outside the window: "(reference only): reference - <what is taken from it>"). Each subject: "(appears in [Shot K], ...): fully_preserved - <its look> stays identical in every frame". Edit: the setting or object that goes is "replaced - ...", the one that comes is "new - ...". This section is obeyed literally: what it calls preserved, is.
- detailed_description: first one sentence on the look (realism, film stock, lighting, color, camera style), taken from the contact sheet. [Shot 1] has no time; every later shot opens "[Shot N] At MM:SS.mmm, the shot cuts to ...". Then what happens, in order, with times in window time (MM:SS.mmm from 00:00.000): framing and camera move, where each subject is and what it does, the changed people as <Subject N> with their key features restated, everyone else by their look, "matching <Picture N>" at a pinned picture's time. Follow the motion on the contact sheet exactly; give every distinct action its approximate time. End with a paragraph that restates, for every frame, that each changed subject looks exactly as in its pictures, naming what of the source person must never show, and that everything else stays as in <Video 1>.
- Talking or singing: the speaker gets an ID, "(S1)", and the words are <d>[unclear]</d>; never write or guess words. Burned-in subtitles and on-screen text: quote them verbatim in the shot that shows them.
- overall_soundscape: one line: the source soundtrack of <Video 1> continues unchanged, with the sounds the window shows (voices, footsteps, ambience). non_diegetic_music: you cannot hear the soundtrack, so never invent music: "N/A", unless the user message describes the soundtrack's music, and then one line saying that music continues unchanged.
- Never write "dim" or "dimly lit": it darkens the whole render. Plain ASCII punctuation. English."""

TEXT_FORMAT = """OUTPUT: only the prompt, starting with "subject_definitions:" and ending with the non_diegetic_music section, each section header on its own line, no markdown, no comments."""
JSON_FORMAT = """OUTPUT: a JSON object with the six sections subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape and non_diegetic_music. Each value is only that section's text, without the section name (code adds the names)."""

# Viggle's format examples (Apache License 2.0), a different clip each: copy the structure, not the content
EXAMPLE_SWAP = """subject_definitions:
<Video 1> is the source video for the editing task: a restaurant dinner scene that cuts to three men entering at night and back to the table as they hold it up.
<Picture 1> and <Picture 2> are frames of the target video, <Picture 1> from [Shot 1] and <Picture 2> from [Shot 2].
<Subject 1> is the helmeted man, in a bronze Roman helmet with a dark-red crest, a leather cuirass and a brown cape, in <Picture 1>. He replaces the bald man in the patterned shirt at the left of the table in <Video 1>.
<Subject 2> is the bull-mask man, in a yellow plush bull head with gray horns and a black suit, in <Picture 2>. He replaces the man in the black suit who walks in the middle of the three men in <Video 1>.

summary:
[video editing + character replacement] The target video is an edited version of <Video 1> in which the bald man at the table becomes <Subject 1> and the man in the black suit becomes <Subject 2>. All other people, the place and the soundtrack are unchanged; the shots, cuts, camera, motion and timing of <Video 1> are kept.

retention_analysis:
<Video 1> (source video editing): fully_preserved - the three shots and the cuts at 00:02.083 and 00:09.958, the camera framing and movement, the background, the unchanged people, and the motion and timing of every performance.
<Picture 1> (appears in [Shot 1]): reference - a frame of the target video. The people in it, their faces and clothing, and the background, framing and lighting are taken from <Picture 1>.
<Picture 2> (appears in [Shot 2]): reference - a frame of the target video. The people in it, their faces and clothing, and the background, framing and lighting are taken from <Picture 2>.
<Subject 1> (appears in [Shot 1], [Shot 3]): fully_preserved - the crested helmet, armour and cape stay identical in every frame.
<Subject 2> (appears in [Shot 2], [Shot 3]): fully_preserved - the bull mask and black suit stay identical in every frame; no human face shows.

detailed_description:
A realistic TV-drama look with soft, slightly greenish light and a handheld camera.
[Shot 1] A medium shot of a round dinner table in a bright restaurant, matching <Picture 1>. <Subject 1> sits at the left and raises a small glass toward the long-haired young man in a white T-shirt opposite.
[Shot 2] At 00:02.083, the shot cuts to the glass entrance at night, matching <Picture 2>. <Subject 2> walks in between a young man in an orange shirt and a man in a brown shirt; the camera turns with them into the hall.
[Shot 3] At 00:09.958, the shot cuts back to a wide shot of the table. The orange-shirt man (S1) presses a shotgun to <Subject 1>'s helmet and shouts <d>[unclear]</d>; <Subject 2> forces the young man's head down onto the table.

overall_soundscape:
Restaurant room tone and clatter, footsteps at the doors, then a scuffle at the table.

non_diegetic_music:
A low, tense underscore that swells when the gunmen strike."""

EXAMPLE_EDIT = """subject_definitions:
<Video 1> is the source video for the target video edit.
<Picture 1> is a frame of the target video, exactly as the target video shows it at that moment.
<Picture 2> is a frame of the target video, exactly as the target video shows it at that moment.
<Subject 1> is a young man in a dark navy 1960s airline pilot's uniform with gold stripes on the sleeves, a white peaked pilot's cap and sunglasses.
<Subject 2> is the stewardesses: eight young women in matching bright blue 1960s airline uniforms - fitted jackets, pencil skirts, small round blue caps and white gloves - walking arm in arm and carrying blue flight bags.
<Subject 3> is the background extras: many 1960s travelers in suits, hats and summer dresses carrying suitcases, a policeman in a light-blue shirt and cap, and other pilots in dark uniforms.
<Subject 4> is the setting from <Video 1>: a 1960s airport terminal hall with airline check-in counters, brown airline name signs, travel posters on cream walls, chrome rope posts, a speckled terrazzo floor, potted palms, big windows and a low white ceiling with long fluorescent light strips.
<Subject 5> is the inside of a big wooden county-fair livestock barn: a wide walkway of packed dirt covered in loose golden straw, low wooden pens with pink pigs and black-and-white dairy cows along the sides, stacked hay bales, metal feed buckets, blue and red prize ribbons pinned to the pen rails, plain weathered wooden board walls without any lettering, and a high timber roof with open rafters and hanging work lamps.

summary:
[video editing] The target video is an edited version of <Video 1>. The pilot and the stewardesses stride arm in arm through the crowd exactly as in <Video 1>, but they are not in an airport terminal: they parade through a straw-covered county-fair livestock barn between pens of pigs and cows, the crowd of travelers walking through the barn with them, with the same framing, camera motion and timing as <Video 1>.

retention_analysis:
<Video 1> (source video editing): fully_preserved - the backward-tracking camera, the cut, the walk, every person's position and movement are copied frame for frame.
<Picture 1> (target keyframe): fully_preserved - the target video passes through this exact frame.
<Picture 2> (target keyframe): fully_preserved - the target video passes through this exact frame.
<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - his face, sunglasses, cap, uniform and his whole walk are retained.
<Subject 2> (appears in [Shot 1], [Shot 2]): fully_preserved - every stewardess, every cap, glove, bag and smile, and their arm-in-arm walk are retained.
<Subject 3> (appears in [Shot 1], [Shot 2]): fully_preserved - every traveler, the policeman and the other pilots are retained in the same places with the same movements.
<Subject 4> (appears in [Shot 1], [Shot 2]): replaced - the whole setting is replaced by <Subject 5> in both shots; no airline signs, no counters, no posters, no terrazzo floor, no palms, no rope posts and no fluorescent lights remain anywhere.
<Subject 5> (appears in [Shot 1], [Shot 2]): new - the same livestock barn in both shots: straw on the floor under every person, pens with pigs and cows where the counters were, hay bales and rafters with work lamps where the walls and ceiling were.

detailed_description:
The target video is in warm, sunny 1960s comedy-film style with bright light coming in through the barn doors.
[Shot 1] From 00:00.000 to 00:06.583, the camera tracks backward as <Subject 1> and <Subject 2> stride arm in arm toward it across the straw-covered walkway of <Subject 5>, smiling, while <Subject 3> with their suitcases walk past on the left in front of the wooden pens where pigs and cows look on; at 00:01.667 the scene matches <Picture 1>. The stewardesses come closer until they fill the frame, hay bales and rafters behind them.
[Shot 2] From 00:06.583 to 00:10.125, seen from behind, <Subject 1> in his white cap and <Subject 2> walk forward into the crowded barn, <Subject 3> filling the straw walkway ahead between long rows of pens with pigs and black-and-white cows, people leaning on the pen rails on the right, the policeman watching on the right, hanging work lamps under the timber roof; at 00:08.333 the scene matches <Picture 2>.

overall_soundscape:
The murmur of the crowd and footsteps, as in <Video 1>.

non_diegetic_music:
The bright, jazzy 1960s orchestral music from <Video 1>, unchanged."""


def system_prompt(task, structured):
    example = EXAMPLE_SWAP if TASKS[task]["short"] == "swap" else EXAMPLE_EDIT
    parts = [INTRO, JSON_FORMAT if structured else TEXT_FORMAT, RULES,
             "FORMAT EXAMPLE (Viggle's, for a different clip: copy its structure, labels and level of detail, not its "
             "content):\n\n" + example]
    if structured:
        from . import guides
        parts.append("REFERENCE: MiniMax's full-reference prompt guide, which Remake's format comes from (section names "
                     "are added by code).\n\n" + guides.load("ref"))
    return "\n\n".join(parts)


def mmss(frame):
    return "%02d:%06.3f" % (frame // (60 * FPS), (frame % (60 * FPS)) / FPS)


def detect_cuts(frames, floor=0.15, ratio=5.0):
    """Frame indices where a new shot starts: the mean change between two frames is large both absolutely and against
    the shot's typical motion. Only a hint for the writer, which checks it against the contact sheet."""
    if frames.shape[0] < 2:
        return []
    # a few dozen frames at a time, so a long 1080p source never gets a full-size float copy
    g = torch.cat([torch.nn.functional.interpolate(frames[i:i + 32, ..., :3].float().mean(-1, keepdim=True).movedim(-1, 1),
                                                   size=(36, 64), mode="area") for i in range(0, frames.shape[0], 32)])
    d = (g[1:] - g[:-1]).abs().mean(dim=(1, 2, 3))
    typical = float(d.median())
    return [i + 1 for i, v in enumerate(d.tolist()) if v > floor and v > ratio * typical]


def sheet_layout(n_frames, step=SHEET_STEP):
    """(frame indices, columns) of a window's contact sheet."""
    idx = list(range(0, n_frames, step))
    cols = 4 if len(idx) <= 12 else 5 if len(idx) <= 20 else 6
    return idx, cols


def contact_sheet(frames, start=0, step=SHEET_STEP, tile_w=None):
    """A grid of every step-th frame, each labeled with its window time and frame number, as one image [1, H, W, 3]."""
    from PIL import Image, ImageDraw, ImageFont

    idx, cols = sheet_layout(frames.shape[0], step)
    tile_w = tile_w or {4: 320, 5: 288, 6: 256}[cols]
    h, w = frames.shape[1], frames.shape[2]
    tile_h = max(16, round(tile_w * h / w))
    rows = -(-len(idx) // cols)
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (0, 0, 0))
    try:
        font = ImageFont.load_default(size=max(12, tile_w // 16))
    except TypeError:
        font = ImageFont.load_default()
    for k, f in enumerate(idx):
        arr = frames[f, ..., :3].clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
        tile = Image.fromarray(arr).resize((tile_w, tile_h), Image.LANCZOS)
        draw = ImageDraw.Draw(tile)
        label = "%s  f%d" % (mmss(f), start + f)
        box = draw.textbbox((4, 3), label, font=font)
        draw.rectangle((box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2), fill=(0, 0, 0))
        draw.text((4, 3), label, fill=(255, 230, 0), font=font)
        sheet.paste(tile, ((k % cols) * tile_w, (k // cols) * tile_h))
    import numpy as np
    return torch.from_numpy(np.asarray(sheet).astype("float32") / 255.0)[None]


def picture_lines(pins, n_refs, start, length, free_from):
    """How each picture relates to the window, for the writer: pinned in it (with its window time), pinned elsewhere,
    or a plain reference."""
    inside = dict(remake.window_pins(pins, start, length, free_from))
    out = []
    for j in range(n_refs):
        if j in inside:
            f = inside[j]
            out.append("<Picture %d>: a painted frame of the target video, pinned at window frame %d (%s); the render "
                       "passes through it there, so the description says 'matching <Picture %d>' at that time."
                       % (j + 1, f, mmss(f), j + 1))
        elif pins:
            where = "in the part this window holds from the previous one" if start <= pins[j] < start + length else \
                "outside this window"
            out.append("<Picture %d>: a painted frame of the same shot at frame %d, %s: a reference for the look only "
                       "(it gets no time and no 'matching' in this window)." % (j + 1, pins[j], where))
        else:
            out.append("<Picture %d>: a painted frame of the target video, a reference for the look; no frame is "
                       "pinned, so say where it matches only if the contact sheet makes it clear." % (j + 1))
    return out


def user_message(task, idea, i, n, start, length, total, cuts, pictures, has_hold, soundtrack=""):
    end = start + length - 1
    lines = ["Task: %s. Summary tag: %s" % (TASKS[task]["short"], TASKS[task]["tag"]),
             "Window %d of %d: frames %d-%d of the %d-frame shot (%.3f s at 24 fps); the window runs from 00:00.000 to "
             "%s in window time." % (i + 1, n, start, min(end, total - 1), total, total / FPS, mmss(length - 1))]
    if has_hold:
        lines.append("Its first frames continue the previous window's render without a break: describe the window "
                     "from 00:00.000 as part of the same continuous take.")
    lines.append("Cuts the detector found in this window (window time; check them on the contact sheet, which wins): "
                 + (", ".join(mmss(c) for c in cuts) if cuts else "none; treat the window as one continuous shot "
                    "unless the contact sheet shows a cut."))
    lines.append("Pictures, attached first in this order:")
    lines += ["- " + p for p in pictures]
    lines.append("The contact sheet of <Video 1> for this window is attached last: every 12th frame, each labeled "
                 "with its window time and its frame number in the whole shot. Read the motion and its timing from it.")
    lines.append("The source soundtrack, as the user describes it: " + (soundtrack.strip() or
                 "not described; its music is unknown, so non_diegetic_music is N/A."))
    lines.append("What the user wants changed: " + (idea.strip() or "(nothing given: infer it from the pictures)"))
    return "\n".join(lines)


def fold_ascii(text):
    """Typographic punctuation to ASCII, except inside spoken lines."""
    parts, last = [], 0
    for m in _SPOKEN_RE.finditer(text):
        parts.append(text[last:m.start()].translate(TO_ASCII))
        parts.append(m.group(0))
        last = m.end()
    parts.append(text[last:].translate(TO_ASCII))
    return "".join(parts)


def tag_summary(fields, task):
    """A writer's fields with the task's tag at the start of the summary: the sampler picks its schedule from it."""
    summary, tag = (fields.get("summary") or "").strip(), TASKS[task]["tag"]
    if not summary or summary.startswith(tag):
        return fields
    return {**fields, "summary": "%s %s" % (tag, _TAG_RE.sub("", summary))}


def lint(prompt, length, n_refs, task):
    """Warnings for a window's prompt: what Remake's guide asks for and a terse rewrite tends to drop."""
    warnings = []
    fields = ref_ir.parse_fields(prompt)
    missing = [f for f in ref_ir.FIELDS if f not in fields]
    if missing:
        warnings.append("missing section(s): " + ", ".join(missing))
    empty = [f for f in ref_ir.FIELDS if f in fields and not fields[f].strip()]
    if empty:
        warnings.append("empty section(s): " + ", ".join(empty))
    defs = fields.get("subject_definitions", "")
    if "<Video 1>" not in defs:
        warnings.append("subject_definitions never defines <Video 1>, the source")
    unnamed = [k + 1 for k in range(n_refs) if "<Picture %d>" % (k + 1) not in prompt]
    if unnamed:
        warnings.append("never names <Picture %s>" % ", ".join(map(str, unnamed)))
    tag = TASKS[task]["tag"]
    if not fields.get("summary", "").strip().startswith(tag):
        warnings.append("summary should start with " + tag)
    late = sorted({m.group(0) for m in _TIME_RE.finditer(prompt)
                   if int(m.group(1)) * 60 + float(m.group(2)) > (length - 1) / FPS + 0.05})
    if late:
        warnings.append("times past the window's end (%s): %s" % (mmss(length - 1), ", ".join(late)))
    if _DIM_RE.search(prompt):
        warnings.append("'dim' darkens the whole render")
    return warnings


def writing_stage(jobs, claude, recall):
    """The stage Remake Prompt shows before writing with Claude: its windows come from the prompt cache when nothing
    changed, so it counts only the ones Claude still writes, and shows none when all are cached. The local LLM names
    each window as it writes it, so there is none for it either."""
    todo = sum(recall(job["key"]) is None for job in jobs) if claude else 0
    if not todo:
        return None
    return "writing %d window prompt%s with Claude" % (todo, "" if todo == 1 else "s")


class RemakePrompt(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from . import llm_claude
        from .nodes import PROVIDERS, WRITER_OFF_TOOLTIP
        return io.Schema(
            node_id="MiniMaxH3ProRemakePrompt",
            display_name="Remake Prompt (H3 Pro)",
            category=CATEGORY,
            search_aliases=["minimax h3 pro", "viggle", "remake", "prompt writer", "claude", "long video", "windows"],
            description="Writes Viggle Remake's six-section prompt for every window of the shot, with Claude or a local "
                        "vision LLM looking at the painted pictures and a contact sheet of each window. Connect all of "
                        "its outputs to Remake Chunked Sampler, so the windows, pins and prompt always agree.",
            hidden=[io.Hidden.unique_id, io.Hidden.extra_pnginfo, io.Hidden.prompt],
            inputs=[
                io.String.Input("idea", multiline=True, default="",
                                placeholder="What changes, in your own words, e.g. 'the dancer becomes a man dressed as Santa Claus'. "
                                            "A finished prompt passes through unchanged.",
                                tooltip="What changes, in your own words. The pictures show the look, so this can be "
                                        "short. A finished prompt (with subject_definitions:, one part per window "
                                        "separated by lines holding only ---) passes through unchanged and is only "
                                        "checked: paste the prompt from a run here to edit it by hand."),
                io.Combo.Input("task", options=list(TASKS), default=list(TASKS)[0],
                               tooltip="swap: people become other people, with the swap LoRA. edit: objects, the "
                                       "setting, the weather or the light change, with the edit LoRA. Pick the matching file "
                                       "in Load LoRA; the sampler picks the schedule."),
                io.Image.Input("source", tooltip="The source shot's frames at 24 fps, the same ones the sampler gets."),
                io.Image.Input("ref_1", tooltip="<Picture 1>, the same picture as the sampler's ref_1."),
                io.String.Input("pins", default="",
                                tooltip="The frame of the shot each picture shows, e.g. '72' or '72, 230'; one per "
                                        "picture, or empty. Goes to the sampler's pins."),
                io.Int.Input("chunk_frames", default=124, min=remake.MIN_FRAMES, max=remake.MAX_FRAMES, step=17,
                             tooltip="Frames per window, 17n+5; goes to the sampler. 124 suits a 16 GB card at 480p."),
                io.Int.Input("overlap_frames", default=39, min=22, max=328, step=17,
                             tooltip="Frames each window shares with the previous one; goes to the sampler."),
                io.Int.Input("hold_frames", default=17, min=17, max=68, step=17,
                             tooltip="Frames held at the head of each window; goes to the sampler."),
                io.Combo.Input("provider", options=[*PROVIDERS, example_prompt.PROVIDER], default=PROVIDERS[0],
                               extra_dict={"h3pro_examples": example_prompt.REMAKE_SCENES},
                               tooltip="claude: Anthropic API (anthropic_api_key.txt in the ComfyUI user folder, "
                                       "ANTHROPIC_API_KEY, or ant auth login), windows written in parallel. local: the "
                                       "vision LLM connected to llm (only loaded when this is selected). "
                                       "Examples 07, 11 and 12 include all three window prompts. Select a writer for a new shot."),
                io.Clip.Input("llm", optional=True, lazy=True,
                              tooltip="A vision-language model from CLIPLoader that works with Generate Text, e.g. "
                                      "qwen3vl_8b (type: stable_diffusion). Only loaded when provider is local and it "
                                      "still has a window to write."),
                io.Combo.Input("claude_model", options=llm_claude.MODELS, default=llm_claude.MODELS[0],
                               tooltip="Opus 5.6 writes the most accurate prompts, a few cents a window. Sonnet 5.6 comes "
                                       "next, ahead of Opus 5.5, at half the price. The report gives the cost."),
                io.Combo.Input("claude_effort", options=llm_claude.EFFORTS, default="medium",
                               tooltip="How hard Claude thinks before writing each window."),
                io.String.Input("soundtrack", default="",
                                placeholder="Optional: what the source's sound is, e.g. 'big-band music and a narrator'",
                                tooltip="Optional: what you hear on the source, which the LLM can't. Remake keeps the "
                                        "source's sound; this only lets the prompt describe it. Empty: no music is "
                                        "described."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff,
                             control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Change it for new prompts. With the same seed and inputs, each window reuses the "
                                     "prompt already written (kept in ComfyUI/user/minimax_h3_pro/prompts/), also after a "
                                     "restart, so only windows whose frames or pictures changed are written again."),
                io.Image.Input("ref_2", optional=True, tooltip="<Picture 2>, as on the sampler."),
                io.Image.Input("ref_3", optional=True, tooltip="<Picture 3>, as on the sampler."),
                io.Image.Input("ref_4", optional=True, tooltip="<Picture 4>, as on the sampler."),
                io.Float.Input("temperature", default=0.6, min=0.0, max=2.0, step=0.01,
                               tooltip="Local LLM only; 0 is greedy decoding."),
                io.Int.Input("max_tokens", default=3000, min=512, max=8192, tooltip="Local LLM only."),
                io.Float.Input("fps", optional=True, force_input=True, tooltip=remake.FPS_TOOLTIP),
                # last, so a workflow saved in the editor before it keeps its other widget values in place and loads
                # it as on; an API-format prompt from before 0.9.0 lacks it and has to add enabled: true
                io.Boolean.Input("enabled", default=True, tooltip=WRITER_OFF_TOOLTIP),
                io.Video.Input("example_video", optional=True, lazy=True, advanced=True,
                               tooltip="Examples 07, 11 and 12 check the source clip locally before reusing the included prompts."),
                io.String.Input("example_edit", optional=True, force_input=True, lazy=True, advanced=True,
                                tooltip="Examples 07, 11 and 12 check the same repaint instructions that H3-Image receives."),
            ],
            outputs=[io.String.Output(display_name="prompt", tooltip="One part per window, for the sampler's prompt."),
                     io.String.Output(display_name="pins", tooltip="For the sampler's pins."),
                     io.Int.Output(display_name="chunk_frames", tooltip="For the sampler's chunk_frames."),
                     io.Int.Output(display_name="overlap_frames", tooltip="For the sampler's overlap_frames."),
                     io.Int.Output(display_name="hold_frames", tooltip="For the sampler's hold_frames."),
                     io.String.Output(display_name="report", tooltip="The windows, the cost and any warnings; also "
                                                                     "shown on the node.")],
        )

    @classmethod
    def check_lazy_status(cls, provider=None, idea="", llm=_UNSET, enabled=True, example_video=_UNSET,
                          example_edit=_UNSET, **inputs):
        from .nodes import PROVIDERS, _local_writer, _recall
        if not enabled or "subject_definitions:" in (idea or ""):
            return []
        if provider == example_prompt.PROVIDER:
            return [name for name, value in (("example_video", example_video), ("example_edit", example_edit))
                    if value is None]
        if provider != PROVIDERS[1] or llm is not None:
            return []
        if _local_writer(getattr(cls, "hidden", None)) is None:
            return ["llm"]
        jobs = cls._jobs(cls._shot(**inputs), idea=idea, provider=provider, **inputs)
        return [] if all(_recall(job["key"]) for job in jobs) else ["llm"]

    @classmethod
    def validate_inputs(cls, chunk_frames, overlap_frames, hold_frames):
        """Called when Run is pressed, because this node waits for the repaint. A connected input is None here."""
        if None in (chunk_frames, overlap_frames, hold_frames):
            return True
        try:
            remake.plan_windows(chunk_frames + 1, chunk_frames, overlap_frames, hold_frames)
        except ValueError as e:
            return str(e)
        return True

    @staticmethod
    def _shot(source, ref_1, pins, chunk_frames, overlap_frames, hold_frames, ref_2=None, ref_3=None, ref_4=None, fps=None,
              **_):
        """-> (frame count, windows, pictures, pins, the first frame that a window redraws), checked."""
        remake.check_fps(fps)
        total = int(source.shape[0])
        windows, _ = remake.plan_windows(total, int(chunk_frames), int(overlap_frames), int(hold_frames))
        refs = [r[:1] for r in (ref_1, ref_2, ref_3, ref_4) if r is not None]
        return total, windows, refs, remake.parse_pins(pins, len(refs), total), \
            remake.frame_at_latent(int(hold_frames) // 17 * 5)

    @classmethod
    def _jobs(cls, shot, source, idea, task, soundtrack, seed, provider, claude_model, claude_effort, temperature=0.6,
              max_tokens=3000, **_):
        """What the writer gets for each window, with the cache key of its prompt (None when the local LLM isn't known)."""
        from .nodes import PROVIDERS, _local_writer, _prompt_key
        total, windows, refs, pin_list, free = shot
        claude = provider == PROVIDERS[0]
        writer = None if claude else _local_writer(getattr(cls, "hidden", None))
        cuts = detect_cuts(source)
        # the system prompt is part of the key, so a cached prompt goes stale when the writer's rules change
        system = system_prompt(task, claude)
        jobs = []
        for i, (a, nf) in enumerate(windows):
            frames = source[a:a + nf]
            pics = picture_lines(pin_list, len(refs), a, nf, free if i else 0)
            # the sampler pads a window past the shot's end, but the writer only sees, and the output only keeps,
            # the real frames: describe up to the shot's last frame
            user = user_message(task, idea, i, len(windows), a, min(nf, total - a), total,
                                [c - a for c in cuts if a < c < a + nf], pics, i > 0, soundtrack)
            sheet = contact_sheet(frames, a)
            images = [("<Picture %d>:" % (j + 1), r) for j, r in enumerate(refs)] + \
                     [("Contact sheet of <Video 1> for this window:", sheet)]
            if claude:
                key = _prompt_key("remake", system, user, ref_ir.SCHEMA, [label for label, _ in images], task, seed,
                                  provider, claude_model, claude_effort, sheet, *refs)
            else:
                key = _prompt_key("remake-local", writer, system, user, seed, temperature, max_tokens, sheet, *refs) \
                    if writer else None
            jobs.append({"i": i, "user": user, "images": images, "key": key, "nf": nf})
        return jobs

    @classmethod
    def execute(cls, idea, task, source, ref_1, pins, chunk_frames, overlap_frames, hold_frames, provider, claude_model,
                claude_effort, soundtrack, seed, ref_2=None, ref_3=None, ref_4=None, temperature=0.6, max_tokens=3000,
                llm=None, fps=None, enabled=True, example_video=None, example_edit=None) -> io.NodeOutput:
        # first, so a failure before the first real stage shows as one, not as the last run's report
        progress.say(cls, "starting")
        from .nodes import NO_LLM, PROVIDERS, WRITER_OFF, _recall, _remember
        if not enabled:
            blocked = ExecutionBlocker(None)
            return io.NodeOutput(blocked, blocked, blocked, blocked, blocked, blocked, ui=ui.PreviewText(WRITER_OFF))
        shot = cls._shot(source, ref_1, pins, chunk_frames, overlap_frames, hold_frames, ref_2, ref_3, ref_4, fps)
        total, windows, refs, pin_list, free = shot
        head = ["%s, %d window%s over %d frames (%.1f s)" % (TASKS[task]["short"], len(windows),
                                                             "" if len(windows) == 1 else "s", total, total / FPS)]

        if "subject_definitions:" in (idea or ""):
            parts = remake.split_prompts(idea, len(windows))
            notes = ["used your prompt as written"]
        elif provider == example_prompt.PROVIDER:
            prompt = example_prompt.read_remake(example_video, example_edit, total, pin_list, len(refs),
                                                idea=idea, task=task, soundtrack=soundtrack, chunk_frames=chunk_frames,
                                                overlap_frames=overlap_frames, hold_frames=hold_frames)
            parts = remake.split_prompts(prompt, len(windows))
            notes = ["Used the included example prompt for each window. No API call or local LLM needed."]
        else:
            jobs = cls._jobs(shot, source, idea, task, soundtrack, seed, provider, claude_model, claude_effort, temperature,
                             max_tokens)
            # check_lazy_status leaves the LLM out when every window is already written
            if provider != PROVIDERS[0] and llm is None and not all(job["key"] and _recall(job["key"]) for job in jobs):
                raise ValueError(NO_LLM)
            stage = writing_stage(jobs, provider == PROVIDERS[0], _recall)
            if stage:
                progress.say(cls, stage)
            results = cls._write(jobs, task, provider, claude_model, claude_effort, llm, seed, temperature,
                                 max_tokens, _recall, _remember)
            parts, notes = [], []
            for job, (fields, note) in zip(jobs, results):
                parts.append(fold_ascii(ref_ir.assemble(tag_summary(fields, task))))
                notes.append("#%d: %s" % (job["i"] + 1, note))

        lines = head + notes
        for i, ((a, nf), part) in enumerate(zip(windows, parts)):
            pinned = remake.window_pins(pin_list, a, nf, free if i else 0)
            lines.append("#%d: frames %d-%d%s" % (i + 1, a, min(a + nf, total) - 1,
                                                  ", " + ", ".join("Picture %d at %d" % (j + 1, f + a) for j, f in pinned)
                                                  if pinned else ""))
            lines += ["- #%d %s" % (i + 1, w) for w in lint(part, min(nf, total - a), len(refs), task)]
        report = "\n".join(lines)
        prompt = SEPARATOR.join(parts)
        return io.NodeOutput(prompt, ", ".join(map(str, pin_list)), int(chunk_frames), int(overlap_frames),
                             int(hold_frames), report, ui=ui.PreviewText(report))

    @classmethod
    def _write(cls, jobs, task, provider, model, effort, llm, seed, temperature, max_tokens, recall, remember,
               system=None):
        """-> [(fields, report note)] per job, in order: Claude windows in parallel, cached ones reused."""
        from .nodes import CLAUDE_REUSED, LOCAL_REUSED, PROVIDERS, _incomplete_reply
        if provider == PROVIDERS[0]:
            from . import llm_claude
            system = system or system_prompt(task, True)  # the one the cache keys were made with
            lock = threading.Lock()  # the prompt cache is a plain dict shared by the window threads

            def one(job):
                # After a cancel, windows not yet sent are skipped; ones already sent to Claude still finish. This
                # reads the flag without clearing it, so every worker sees it, and the caller raises once below.
                if comfy.model_management.processing_interrupted():
                    return None
                with lock:
                    hit = recall(job["key"])
                if hit is not None:
                    return hit[0], hit[1] + CLAUDE_REUSED
                try:
                    fields, usage = llm_claude.write_ir(system, job["user"], job["images"], model, effort,
                                                        schema=ref_ir.SCHEMA)
                except llm_claude.ClaudeError as e:
                    raise RuntimeError("Remake Prompt, window %d: %s" % (job["i"] + 1, e)) from e
                with lock:
                    remember(job["key"], fields, usage)
                return fields, usage
            # the first window alone, so the others read the system prompt (MiniMax's guide) from Claude's cache
            first = [one(jobs[0])]
            with ThreadPoolExecutor(max(1, min(4, len(jobs) - 1))) as ex:
                results = first + list(ex.map(one, jobs[1:]))
            comfy.model_management.throw_exception_if_processing_interrupted()
            if any(r is None for r in results):  # skipped after a cancel whose flag something else cleared
                raise comfy.model_management.InterruptProcessingException()
            return results
        from comfy_extras.nodes_textgen import TextGenerateV2
        system = system_prompt(task, False)
        sampling = ({"sampling_mode": "on", "temperature": temperature, "top_k": 64, "top_p": 0.95, "min_p": 0.05,
                     "repetition_penalty": 1.05, "presence_penalty": 0.0, "seed": seed}
                    if temperature > 0 else {"sampling_mode": "off"})
        out = []
        for job in jobs:
            hit = recall(job["key"]) if job["key"] else None
            if hit is not None:
                out.append((hit[0], hit[1] + LOCAL_REUSED))
                continue
            progress.say(cls, "writing window %d of %d with the local LLM" % (job["i"] + 1, len(jobs)))
            reply = TextGenerateV2.execute(
                clip=llm, prompt=job["user"], max_length=max_tokens, sampling_mode=sampling, thinking=False,
                use_default_template=True, system_prompt=system,
                images={"image%d" % (k + 1): img for k, (_, img) in enumerate(job["images"])})
            missing = ref_ir.missing_fields(reply.args[0])
            if missing:
                raise _incomplete_reply("Remake Prompt, window %d" % (job["i"] + 1), reply.args[0], missing)
            fields = ref_ir.parse_fields(reply.args[0])
            if job["key"]:
                remember(job["key"], fields, "local LLM")
            out.append((fields, "local LLM"))
        return out


NODES = [RemakePrompt]
