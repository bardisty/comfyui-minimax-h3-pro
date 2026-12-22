"""MiniMax H3 Pro nodes, built on ComfyUI's native H3 support (comfy_extras.nodes_minimax_h3). Each node leaves
the model-facing work to the stock implementation and adds only what it lacks.
"""

import hashlib
import json
import logging
import math
import os
import re

import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.samplers
import comfy.utils
import folder_paths
import node_helpers
import nodes
from comfy_api.latest import ComfyExtension, io, ui
from comfy_execution.graph import ExecutionBlocker
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, align_frame_count

from . import context_ir, example_prompt, progress

CATEGORY = "MiniMax H3 Pro"
FPS = 24
GRID = 32
# the stock canvas: 768 short edge, area capped at 768 x 1344
NATIVE_SHORT = 768
AREA_CAP_RATIO = 1344 / 768

RESOLUTIONS = {
    "768p (native, best)": 768,
    "704p": 704,
    "640p": 640,
    "544p (fast)": 544,
    "480p (draft)": 480,
}
ASPECTS = {"16:9": 16 / 9, "9:16": 9 / 16, "3:2": 3 / 2, "2:3": 2 / 3, "4:3": 4 / 3, "3:4": 3 / 4, "1:1": 1.0, "21:9": 21 / 9}
FITS = ["crop to fill", "stretch (stock)"]


def h3_canvas(width, height, short_edge):
    """H3's adapt_canvas generalized to any short edge: short edge `short_edge`, area capped at short^2 * 1344/768,
    each side rounded to 32. At 768 it reproduces the stock canvas exactly."""
    ratio = width / height
    nom_w, nom_h = (short_edge * ratio, short_edge) if ratio >= 1.0 else (short_edge, short_edge / ratio)
    cap = short_edge * short_edge * AREA_CAP_RATIO
    if nom_w * nom_h > cap:
        s = math.sqrt(cap / (nom_w * nom_h))
        nom_w, nom_h = nom_w * s, nom_h * s
    return (max(GRID, round(nom_w / GRID) * GRID), max(GRID, round(nom_h / GRID) * GRID))


def hires_size(width, height, scale):
    """The hi-res pass's (width, height): the canvas times `scale`, each side a multiple of 32."""
    return tuple(max(GRID, round(side * scale / GRID) * GRID) for side in (width, height))


def fit_image(image, width, height, fit):
    img = image[:1, ..., :3]
    if img.shape[2] == width and img.shape[1] == height:
        return img.clamp(0.0, 1.0)
    samples = img.movedim(-1, 1)
    crop = "center" if fit == FITS[0] else "disabled"
    return comfy.utils.common_upscale(samples, width, height, "lanczos", crop).movedim(1, -1).clamp(0.0, 1.0)


OLD_HIRES_TOOLTIP = ("For older workflows. Use the same output on Hi-Res Size, so that changing the hi-res size doesn't "
                     "render pass 1 again.")


class H3ProCanvas(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProCanvas",
            display_name="Canvas & Timing (H3 Pro)",
            category=CATEGORY,
            search_aliases=["minimax h3 pro", "resolution", "duration", "frame count", "aspect ratio"],
            description="Picks the H3 canvas from the first frame's aspect ratio (768 short edge, the only size MiniMax trained "
                        "recipes for), crops the keyframes to it instead of stretching, and snaps the duration to the model's "
                        "17k+5 frame grid at 24 fps.",
            inputs=[
                io.Image.Input("first_frame", optional=True,
                               tooltip="The image the video starts on. Its aspect ratio picks the canvas."),
                io.Image.Input("last_frame", optional=True, tooltip="The image the video ends on."),
                io.Combo.Input("resolution", options=list(RESOLUTIONS), default="768p (native, best)",
                               tooltip="Short edge of the canvas. 768p is H3's native size; smaller is faster but softer."),
                io.Float.Input("seconds", default=5.0, min=0.5, max=15.08, step=0.01,
                               tooltip="Target duration; the shortest clip is 22 frames (0.917 s). Snapped up to the 17k+5 grid (5.0 -> 5.167s, 8.0 -> 8.000s exactly). "
                                       "H3 was trained on about 4.5 to 15 s; shorter clips lose motion quality."),
                io.Combo.Input("fit", options=FITS, default=FITS[0],
                               tooltip="crop to fill: center-crop the keyframes to the canvas aspect (no distortion). "
                                       "stretch: the stock node's behavior, distorts when the aspect differs."),
                io.Combo.Input("aspect_without_image", options=list(ASPECTS), default="16:9",
                               tooltip="Canvas aspect when no keyframe is connected (text-to-video)."),
                # web/canvas_settings.js hides it while no hires_ output is connected
                io.Float.Input("hires_scale", default=1.5, min=1.0, max=2.5, step=0.05,
                               tooltip="Only for the hires_ outputs, which older workflows use. A change here renders pass 1 "
                                       "again; Hi-Res Size sets the same scale without that."),
            ],
            outputs=[
                io.Image.Output(display_name="first_frame", tooltip="The first frame fitted to the canvas."),
                io.Image.Output(display_name="last_frame", tooltip="The last frame fitted to the canvas."),
                io.Int.Output(display_name="width", tooltip="Canvas width, a multiple of 32."),
                io.Int.Output(display_name="height", tooltip="Canvas height, a multiple of 32."),
                io.Int.Output(display_name="length", tooltip="Frame count on H3's 17k+5 grid."),
                io.Float.Output(display_name="seconds", tooltip="The real duration after snapping to the frame grid."),
                io.Int.Output(display_name="hires_width", tooltip=OLD_HIRES_TOOLTIP),
                io.Int.Output(display_name="hires_height", tooltip=OLD_HIRES_TOOLTIP),
                io.Image.Output(display_name="hires_first_frame", tooltip=OLD_HIRES_TOOLTIP),
                io.Image.Output(display_name="hires_last_frame", tooltip=OLD_HIRES_TOOLTIP),
            ],
        )

    @classmethod
    def execute(cls, resolution, seconds, fit, aspect_without_image="16:9", hires_scale=1.5, first_frame=None,
                last_frame=None) -> io.NodeOutput:
        short = RESOLUTIONS[resolution]
        anchor = first_frame if first_frame is not None else last_frame
        if anchor is not None:
            width, height = h3_canvas(anchor.shape[2], anchor.shape[1], short)
        else:
            width, height = h3_canvas(ASPECTS[aspect_without_image] * 1000, 1000, short)
        length = align_frame_count(max(5, math.ceil(seconds * FPS - 1e-6)))
        actual = length / FPS
        first = fit_image(first_frame, width, height, fit) if first_frame is not None else None
        last = fit_image(last_frame, width, height, fit) if last_frame is not None else None
        hires_w, hires_h = hires_size(width, height, hires_scale)
        # fitted from the source image, so the hi-res keyframes keep the detail that the canvas-sized copy lost
        same_hires = (hires_w, hires_h) == (width, height)
        hires_first = first if same_hires else (fit_image(first_frame, hires_w, hires_h, fit) if first_frame is not None else None)
        hires_last = last if same_hires else (fit_image(last_frame, hires_w, hires_h, fit) if last_frame is not None else None)
        info = "%dx%d, %d frames = %.3f s" % (width, height, length, actual)
        if length < 107:
            info += "\n- under ~4.5 s is below H3's trained range"
        for name, frame in (("first_frame", first_frame), ("last_frame", last_frame)):
            if frame is not None:
                src = frame.shape[2] / frame.shape[1]
                if abs(src - width / height) > 0.02:
                    info += "\n- %s aspect %.3f vs canvas %.3f: %s" % (name, src, width / height,
                                                                    "cropped" if fit == FITS[0] else "STRETCHED")
        return io.NodeOutput(first, last, width, height, length, actual, hires_w, hires_h, hires_first, hires_last,
                             ui=ui.PreviewText(info))


class H3ProHiResSize(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProHiResSize",
            display_name="Hi-Res Size (H3 Pro)",
            category=CATEGORY,
            search_aliases=["minimax h3 pro", "hires fix", "upscale", "2k", "resolution", "hires scale"],
            description="Sets the size of the hi-res pass and fits the keyframes to it. It's separate from Canvas & Timing so "
                        "that changing the size runs only the hi-res pass again, not pass 1.",
            inputs=[
                io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=GRID, force_input=True,
                             tooltip="From Canvas & Timing."),
                io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=GRID, force_input=True,
                             tooltip="From Canvas & Timing."),
                io.Image.Input("first_frame", optional=True,
                               tooltip="The original image that goes into Canvas & Timing's first_frame, not the fitted one "
                                       "that comes out, so the hi-res keyframe keeps its detail."),
                io.Image.Input("last_frame", optional=True,
                               tooltip="The original image that goes into Canvas & Timing's last_frame."),
                io.Float.Input("hires_scale", default=1.5, min=1.0, max=2.5, step=0.05,
                               tooltip="Size of the hi-res pass relative to the canvas (768p x 1.5 = about 2K). The "
                                       "latent upscaler is trained at 2/2.25/2.5x and degrades below 1.5x; 1.5x avoided "
                                       "artifacts in dark skies that 2x showed in community tests."),
                io.Combo.Input("fit", options=FITS, default=FITS[0], advanced=True,
                               tooltip="How the frames fit the size. Use the same setting as on Canvas & Timing."),
            ],
            outputs=[
                io.Int.Output(display_name="hires_width", tooltip="For MiniMax H3 Latent Upscale With Model's width."),
                io.Int.Output(display_name="hires_height", tooltip="For MiniMax H3 Latent Upscale With Model's height."),
                io.Image.Output(display_name="hires_first_frame",
                                tooltip="The first frame at the hi-res size, for Hi-Res Pass's first_frame."),
                io.Image.Output(display_name="hires_last_frame",
                                tooltip="The last frame at the hi-res size, for Hi-Res Pass's last_frame."),
            ],
        )

    @classmethod
    def execute(cls, width, height, hires_scale, fit=FITS[0], first_frame=None, last_frame=None) -> io.NodeOutput:
        hires_w, hires_h = hires_size(width, height, hires_scale)
        info = "%dx%d, %gx the %dx%d canvas" % (hires_w, hires_h, hires_scale, width, height)
        frames = []
        for name, frame in (("first_frame", first_frame), ("last_frame", last_frame)):
            frames.append(None if frame is None else fit_image(frame, hires_w, hires_h, fit))
            if frame is not None and (hires_w, hires_h) != (width, height) == (frame.shape[2], frame.shape[1]):
                info += ("\n- %s is only canvas-sized, so the hi-res keyframe gets no extra detail; if the original image is "
                         "larger, connect that instead of Canvas & Timing's %s" % (name, name))
        return io.NodeOutput(hires_w, hires_h, *frames, ui=ui.PreviewText(info))


# The two writers are shared with Remake. Included prompts are specific to the shipped scenes. web/claude_settings.js
# shows claude_* widgets for Claude and the widgets in LOCAL for the local writer.
PROVIDERS = ["claude", "local LLM (llm input)"]
# the default of a lazy input that isn't connected: ComfyUI leaves an unconnected input out of check_lazy_status and
# passes None for a connected one that hasn't run yet, so only a connected input is worth asking for
_UNSET = object()
# character reference slots, named after the picture each one is in the prompt (the first frame is <Picture 1>)
CHARACTER_SLOTS = ["picture_%d" % n for n in range(2, 10)]
TASK_NAMES = {"i2va": "image to video", "fl2va": "first and last frame", "l2va": "last frame", "t2va": "text to video"}


def _finished(idea, ref_format):
    """A finished prompt in the format this run writes passes through unchanged."""
    return ("subject_definitions:" if ref_format else "integrated_multimodal_description:") in (idea or "")


def _missing_sound(fields, sound, can_enhance):
    """Report lines for a sound field the setting wants but the text doesn't have (assemble writes it as N/A).
    can_enhance: turning enhance on would have the field written (plain text with enhance off)."""
    mode = context_ir.SOUND_MODES[sound]
    other = ", or turn enhance on" if can_enhance else ""
    notes = []
    if mode["soundscape"] and not (fields.get("overall_soundscape") or "").strip():
        notes.append("- your text has no overall_soundscape:, so it was written as N/A and H3 gets no ambient sound; add "
                     "an overall_soundscape: line%s" % other)
    if mode["music"] and sound != "auto" and not (fields.get("non_diegetic_music") or "").strip():
        notes.append("- your text has no non_diegetic_music:, so it was written as N/A and H3 gets no music; add a "
                     "non_diegetic_music: line%s" % other)
    return notes


def _enforce_sound(fields, sound):
    """The sound setting decides the music and soundscape fields. -> (fields, a report line for each one that it
    replaced), so that a prompt used as written never loses a field without saying so."""
    out = context_ir.enforce_sound(fields, sound)
    notes = []
    for name in ("non_diegetic_music", "overall_soundscape"):
        before = (fields.get(name) or "").strip()
        if before and before.upper() != "N/A" and out.get(name) == "N/A":
            notes.append("- sound is '%s', so the %s field was replaced with N/A; pick a sound setting that includes "
                         "it to keep it" % (sound, name))
    return out, notes


# The prompts Claude or a local LLM already wrote, keyed by everything a prompt depends on, in memory and in
# ComfyUI/user/minimax_h3_pro/prompts/ so that they outlast a restart. ComfyUI's own cache reruns a node when anything
# upstream changes, such as the hi-res scale on Canvas & Timing, and is empty after a restart; either would pay Claude
# again, or load the local LLM again, for the same prompt.
_PROMPTS = {}
_PROMPTS_MAX = 32
_PROMPT_FILES_MAX = 500


def _prompt_dir():
    import folder_paths
    return os.path.join(folder_paths.get_user_directory(), "minimax_h3_pro", "prompts")


def _recall(key):
    hit = _PROMPTS.get(key)
    if hit is not None:
        return hit
    try:
        with open(os.path.join(_prompt_dir(), key + ".json"), encoding="utf-8") as f:
            saved = json.load(f)
        hit = (dict(saved["fields"]), saved["note"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    _PROMPTS[key] = hit
    return hit


def _prompt_key(*parts):
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, torch.Tensor):
            t = part[:1].detach()
            if t.dtype != torch.float32:
                t = t.float()
            if t.device.type != "cpu":
                t = t.cpu()
            t = t.contiguous()
            h.update(repr(tuple(t.shape)).encode())
            if t.numel():  # memoryview can't cast an empty view
                h.update(memoryview(t.numpy()).cast("B"))
        else:
            h.update(repr(part).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def _remember(key, fields, note):
    _PROMPTS.pop(key, None)
    _PROMPTS[key] = (dict(fields), note)
    while len(_PROMPTS) > _PROMPTS_MAX:
        _PROMPTS.pop(next(iter(_PROMPTS)))
    try:
        folder = _prompt_dir()
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, key + ".json"), "w", encoding="utf-8") as f:
            json.dump({"fields": dict(fields), "note": note}, f, ensure_ascii=False)
        names = [n for n in os.listdir(folder) if n.endswith(".json")]
        if len(names) > _PROMPT_FILES_MAX:
            files = sorted((os.path.join(folder, n) for n in names), key=os.path.getmtime)
            for old in files[:-_PROMPT_FILES_MAX]:
                os.remove(old)
    except OSError:
        pass  # a prompt that can't be saved is still used for this run


CLAUDE_REUSED = " (reused, Claude not called: same seed and inputs as an earlier run)"
LOCAL_REUSED = " (reused, the LLM wasn't loaded: same seed and inputs as an earlier run)"


def _is_link(value):
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int)


def _local_writer(hidden):
    """The LLM connected to llm as this run was queued, for the cache key of what it writes: its loader and every node
    and setting before it, so another model never gets this one's prompts. None when llm isn't connected or the graph
    isn't known; the prompt isn't kept then."""
    graph = getattr(hidden, "prompt", None) or {}

    def source(link):
        node = graph[link[0]]
        return node["class_type"], link[1], sorted((name, source(value) if _is_link(value) else value)
                                                   for name, value in node["inputs"].items())

    link = graph.get(str(getattr(hidden, "unique_id", "")), {}).get("inputs", {}).get("llm")
    return repr(source(link)) if _is_link(link) else None


def _incomplete_reply(node, reply, missing):
    """The error for a local LLM's reply that isn't a whole prompt. Going on would render for minutes from text that
    H3 can't use."""
    start = " ".join((reply or "").split())
    start = start[:200] + ("..." if len(start) > 200 else "")
    return RuntimeError("%s: the local LLM's reply isn't a complete prompt (it has no %s). Run it again with a new seed, "
                        "raise max_tokens, or use a stronger model. %s"
                        % (node, ", ".join(missing), 'The reply starts: "%s"' % start if start else "The reply was empty."))


def _local_lines(dialogue):
    """The dialogue rows for a local LLM, each with its language. Asking for it here costs nothing; without it the tag
    can't be written, and the LLM is likely to leave it out or make it up."""
    lines = context_ir.name_languages(context_ir.parse_dialogue(dialogue))
    for line in lines:
        if not line["language"]:
            speaker = line["speaker"] + ": " if line.get("speaker") else ""
            raise ValueError("Context-IR Prompt can't tell the language of dialogue line %d. Write it before the words, such "
                             "as: %s[English] %s" % (line["n"], speaker, line["text"]))
    return lines


LOCAL_TRIES = 3


def _write_local(cls, ask, rules, name, lines, seed, temperature):
    """The local LLM's prompt -> (fields, report lines). `ask` takes a seed and returns the reply, `rules` is the module
    that reads it (context_ir or ref_ir) and `name` its description field. A small model sometimes leaves dialogue out or
    mixes up its order, so it is asked again with the next seeds, and the reply with the fewest mistakes counts."""
    best, tries = None, LOCAL_TRIES if lines and temperature > 0 else 1  # greedy decoding gives the same reply again
    for i in range(tries):
        progress.say(cls, "writing the prompt with the local LLM" + (
            ", try %d of %d to get the dialogue right" % (i + 1, tries) if i else ""))
        reply = ask((seed + i) % (1 << 64))
        missing = rules.missing_fields(reply)
        if missing:
            if best is None:
                raise _incomplete_reply("Context-IR Prompt", reply, missing)
            continue
        fields = rules.parse_fields(reply)
        fields[name], tagged = context_ir.tag_speech(fields[name], lines)
        left = len(context_ir.dialogue_warnings(fields[name], lines))
        if best is None or left < best[0]:
            best = left, fields, tagged
        if not left:
            break
    left, fields, tagged = best
    _check_spoken(fields[name], lines, i + 1)
    return fields, ["local LLM" + (", %d tries to get the dialogue right" % (i + 1) if i else "")] + (
        ["added the speech tags that the LLM left out of %d dialogue line%s" % (tagged, "" if tagged == 1 else "s")]
        if tagged else [])


def _check_spoken(description, lines, tries):
    """Stops when none of the dialogue would be spoken: such a prompt reads as finished, but the scene would render
    without a voice. One with only some lines missing goes on, and its report names them."""
    if not lines or "<d>" in description:
        return
    asked = " in %d tries" % tries if tries > 1 else ""
    if any(line["text"] in description for line in lines):
        raise RuntimeError("Context-IR Prompt: the local LLM wrote your dialogue without H3's speech tags%s, so H3 may "
                           "show it as text instead of speaking it. Change seed and run it again, or use a stronger "
                           "model." % asked)
    raise RuntimeError("Context-IR Prompt: the local LLM left out all of your dialogue%s, so nobody would speak. "
                       "Change seed and run it again, or use a stronger model." % asked)


def _dialogue_advice(warnings, provider):
    """What to do about lines that the writer left out or changed, after the warnings that name them."""
    if not any(w.startswith("dialogue line") for w in warnings):
        return []
    return ["to fix the dialogue, change seed for a new prompt%s, or paste this prompt into idea and correct it there"
            % (" (Claude charges for it)" if provider == PROVIDERS[0] else "")]


def _dialogue_note(lines):
    """How the dialogue rows were read: a colon early in a row makes the words before it the speaker."""
    rows = ["%d) %s\"%s\"" % (l["n"], (l["speaker"] + ": ") if l.get("speaker") else "",
                               ("[%s] " % l["language"] if l.get("language") else "") + l["text"]) for l in lines]
    return "dialogue read as: " + "  ".join(rows)


def _as_written(warnings, finished):
    """For text used as written, a dialogue line missing from it wasn't lost: nothing writes dialogue in."""
    return [w.replace(" is missing or reworded:", " isn't in your text (dialogue is only written in when enhance is on):")
             .replace("; run it again with a new seed, or write them in",
                      "; write them in" + ("" if finished else ", or turn enhance on to have them written"))
            for w in warnings]


def _as_written_note(finished, dialogue, music, camera, motion):
    """The report line for text used as written, naming the filled-in settings that only a writer reads."""
    note = "used your finished prompt as written" if finished else "enhance is off: used your text as written"
    unused = [name for name, filled in (("dialogue", dialogue.strip()), ("music", music.strip()),
                                        ("camera", camera != "auto"), ("motion", motion != "auto")) if filled]
    return note + (" (not used, since only a writer reads them: %s)" % ", ".join(unused) if unused else "")


WRITER_OFF_TOOLTIP = ("Off: the prompt isn't written (no Claude call) and every node after this one is skipped, so a "
                      "run stops here, for example to check the pictures this node would read first. Nodes that don't "
                      "wait on this one, such as the model loaders, still run. On: write and render.")
WRITER_OFF = ("writing is off (enabled, or the switch wired to it, is false), so the nodes after this one are skipped; "
              "turn it on to write the prompt and render")

NO_LLM = ("provider is local but nothing is connected to llm. If the loader is bypassed (purple), select it and press "
          "Ctrl+B.")


class H3ProContextIR(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from . import llm_claude
        return io.Schema(
            node_id="MiniMaxH3ProContextIR",
            display_name="Context-IR Prompt (H3 Pro)",
            category=CATEGORY,
            search_aliases=["minimax h3 pro", "prompt enhancer", "prompt writer", "claude", "dialogue", "lip sync"],
            description="Produces the structured prompt H3 was trained on (alignment line + integrated_multimodal_description / "
                        "overall_soundscape / non_diegetic_music). Claude or a local vision LLM rewrites your idea while "
                        "looking at the keyframes, like MiniMax's closed H3-Context-IR. Code assembles the result, enforces "
                        "the sound setting and lints it. Character references connect to picture_2, picture_3... and are "
                        "<Picture 2>, <Picture 3>... in the prompt; connect the same ones to the same slots on Image + "
                        "References to Video.",
            hidden=[io.Hidden.unique_id, io.Hidden.extra_pnginfo, io.Hidden.prompt],
            inputs=[
                io.String.Input("idea", multiline=True, default="",
                                placeholder="What happens, in your own words. A finished Context-IR prompt is used as "
                                            "written; of the settings below, only sound still applies.",
                                tooltip="What happens, in your own words. A finished Context-IR prompt (one that already has "
                                        "the fields) is never rewritten, only given the correct alignment line and sound setting."),
                io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=GRID, force_input=True,
                             tooltip="From Canvas & Timing."),
                io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=GRID, force_input=True,
                             tooltip="From Canvas & Timing."),
                io.Int.Input("length", default=124, min=5, max=3600, force_input=True,
                             tooltip="Frame count, from Canvas & Timing."),
                io.Image.Input("first_frame", optional=True,
                               tooltip="The first frame from Canvas & Timing; Claude looks at it, and it becomes <Picture 1>. "
                                       "Character references go in picture_2...: connect the same ones to the same "
                                       "slots on Image + References to Video."),
                io.Image.Input("last_frame", optional=True, tooltip="The last frame from Canvas & Timing."),
                io.Autogrow.Input("character_refs", optional=True, template=io.Autogrow.TemplateNames(
                    input=io.Image.Input("ref", tooltip="Character identity reference (a character sheet, a face "
                                                        "close-up), <Picture N> in the prompt. Connected references "
                                                        "switch the prompt to the ref2va format; connect the same ones "
                                                        "to the same slots on Image + References to Video."),
                    names=CHARACTER_SLOTS, min=0)),
                io.Combo.Input("provider", options=[*PROVIDERS, example_prompt.PROVIDER], default=PROVIDERS[0],
                               extra_dict={"h3pro_examples": example_prompt.SCENES},
                               tooltip="claude: Anthropic API (anthropic_api_key.txt in the ComfyUI user folder, "
                                       "ANTHROPIC_API_KEY, or ant auth login), "
                                       "with MiniMax's full prompt guide as reference (downloaded on first use). "
                                       "local: the vision LLM connected to llm (only loaded when this is selected). "
                                       "Examples 01 through 06, 08 and 12 include prompts. Select a writer to change the scene."),
                io.Clip.Input("llm", optional=True, lazy=True,
                              tooltip="A vision-language model from CLIPLoader that works with Generate Text, e.g. qwen3vl_8b "
                                      "(type: stable_diffusion). Only loaded when provider is local and it hasn't "
                                      "written this prompt yet."),
                io.Audio.Input("example_audio", optional=True, lazy=True, advanced=True,
                               tooltip="Example 05 checks the trimmed recording against the included prompt locally. "
                                       "Neither Claude nor the local writer receives audio. For lip sync, connect the "
                                       "recording to drive_audio on Image to Video."),
                io.Video.Input("example_video", optional=True, lazy=True, advanced=True,
                               tooltip="Example 06 checks the source clip locally before reusing the knight prompt. "
                                       "This input never sends video to a prompt writer."),
                io.String.Input("example_caption", optional=True, force_input=True, lazy=True, advanced=True,
                                tooltip="Example 08 checks the H3-Image caption before reusing the cook's video prompt. "
                                        "Change the keyframe seed to try another composition with the same caption."),
                io.String.Input("example_swap", optional=True, force_input=True, lazy=True, advanced=True,
                                tooltip="Example 12 checks the three swap prompts before reusing Santa's face prompt."),
                io.Combo.Input("claude_model", options=llm_claude.MODELS, default=llm_claude.MODELS[0],
                               tooltip="Opus 5.6 writes the most accurate prompts for a few cents each. Sonnet 5.6 comes "
                                       "next, ahead of Opus 5.5, at half the price. Fable 5.2 costs about twice as much as "
                                       "Opus, and Haiku 5.5 is the cheapest and the weakest writer. The report gives each "
                                       "prompt's cost."),
                io.Combo.Input("claude_effort", options=llm_claude.EFFORTS, default="medium",
                               tooltip="How hard Claude thinks before writing. medium is a good default for one prompt; "
                                       "a prompt costs a few cents on Opus."),
                io.Combo.Input("sound", options=list(context_ir.SOUND_MODES), default="effects & ambience, no music",
                               tooltip="effects & ambience, no music: natural sound only. auto: natural sound, plus "
                                       "music only when the idea asks for it or the scene is quiet. effects & ambience + "
                                       "music: both. music only: no natural sound. silent: neither. Enforced in code: "
                                       "when music is off, non_diegetic_music is always N/A and any music mention is "
                                       "flagged in the report."),
                io.String.Input("music", default="", tooltip="Optional music direction, used only when sound includes music."),
                io.Combo.Input("camera", options=context_ir.CAMERA_MODES, default="auto",
                               tooltip="auto lets the LLM choose. Otherwise it writes this move with amplitude and speed."),
                io.Combo.Input("motion", options=list(context_ir.MOTION_MODES), default="auto",
                               tooltip="How much the subjects move. auto follows the idea."),
                io.String.Input("dialogue", multiline=True, default="",
                                placeholder="Spoken lines, one per row, word for word. Empty: nobody speaks. Quote a "
                                            "line that has a colon in it.\n"
                                            "girl: Look, it's melting!\n[French] De tout mon amour.",
                                tooltip="Spoken lines, one per row, used word for word. Optional speaker and language: "
                                        "\"girl: Look, it's melting!\", \"[French] De tout mon amour.\" Empty: nobody speaks. A finished "
                                        "prompt keeps its own lines. Put a line that has a colon in it in quotes, or the words before the "
                                        "colon are read as the speaker."),
                io.String.Input("reference_notes", default="",
                                placeholder="Optional, with character references: who is who, e.g. <Picture 2> and "
                                            "<Picture 3>: Maya",
                                tooltip="Optional: who is who in the references, e.g. '<Picture 2> and <Picture 3>: "
                                        "Maya'. The slot picture_2 is <Picture 2>, and so on."),
                io.Combo.Input("prompt_format", options=["auto", "ref2va"], default="auto",
                               tooltip="auto: the ref2va format when character refs are connected, otherwise image-to-video "
                                       "(fl2va). ref2va: always the ref2va format, also with no refs (for workflows "
                                       "running the ref2va model)."),
                io.Boolean.Input("enhance", default=True, tooltip="Rewrite the idea with the LLM. Off: format and lint only."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff,
                             control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Change it for a different take. Claude has no seed, but a new value asks it again "
                                     "and pays for a new prompt. With the same seed, idea, settings, canvas, length and "
                                     "images, the node reuses the prompt Claude or the local LLM already wrote (kept in "
                                     "ComfyUI/user/minimax_h3_pro/prompts/), also after a restart."),
                io.Float.Input("temperature", default=0.6, min=0.0, max=2.0, step=0.01,
                               tooltip="Local LLM only; 0 is greedy decoding."),
                io.Int.Input("max_tokens", default=1400, min=256, max=8192, tooltip="Local LLM only."),
                # last, so a workflow saved in the editor before it keeps its other widget values in place and loads
                # it as on; an API-format prompt from before 0.9.0 lacks it and has to add enabled: true
                io.Boolean.Input("enabled", default=True, tooltip=WRITER_OFF_TOOLTIP),
            ],
            outputs=[io.String.Output(display_name="prompt", tooltip="The finished Context-IR prompt, for Image to Video."),
                     io.String.Output(display_name="report", tooltip="What was done and any warnings; also shown on the "
                                                                     "node after a run.")],
        )

    @classmethod
    def check_lazy_status(cls, provider=PROVIDERS[0], enhance=True, idea="", llm=_UNSET, character_refs=None,
                          prompt_format="auto", enabled=True, example_audio=_UNSET, example_video=_UNSET,
                          example_caption=_UNSET, example_swap=_UNSET, **inputs):
        if not enabled:
            return []
        # a finished prompt in either format needs no LLM: it passes through, or execute stops on the wrong format
        finished = _finished(idea, False) or _finished(idea, True)
        if not enhance or finished:
            return []
        if provider == example_prompt.PROVIDER:
            return [name for name, value in (("example_audio", example_audio), ("example_video", example_video),
                                             ("example_caption", example_caption), ("example_swap", example_swap))
                    if value is None]
        if provider != PROVIDERS[1] or llm is not None:
            return []
        # ComfyUI hands this method each reference as (image, slot name), and (None, name) when none is connected
        slots = character_refs if isinstance(character_refs, dict) else {}
        refs = {name: ref[0] if isinstance(ref, tuple) else ref for name, ref in slots.items()}
        key = cls._local_key(idea=idea, refs=_ordered_refs(refs), prompt_format=prompt_format, **inputs)
        return [] if key and _recall(key) else ["llm"]

    @classmethod
    def _local_key(cls, idea, refs, prompt_format, width=None, height=None, length=None, sound=None, music="",
                   camera=None, motion=None, dialogue="", seed=0, temperature=0.0, max_tokens=0, first_frame=None,
                   last_frame=None, reference_notes="", **_):
        """The cache key of the prompt a local LLM writes: the LLM, the request it gets and its sampling settings. None
        when the LLM isn't known (see _local_writer)."""
        writer = _local_writer(getattr(cls, "hidden", None))
        if writer is None:
            return None
        seconds, lines = length / FPS, _local_lines(dialogue)
        if refs or prompt_format == "ref2va":
            from . import ref_ir
            images = [first_frame, *refs]
            request = (ref_ir.system_prompt(False),
                       ref_ir.user_message(idea, seconds, length, width, height, len(refs), reference_notes, sound, music,
                                           camera, motion, lines, structured=False))
        else:
            images = [first_frame, last_frame]
            mode = context_ir.task_mode(first_frame is not None, last_frame is not None)
            request = (context_ir.system_prompt(False),
                       context_ir.user_message(idea, mode, seconds, length, width, height, sound, music, camera, motion,
                                               lines, structured=False))
        return _prompt_key("local", writer, request, seed, temperature, max_tokens, *images)

    @classmethod
    def execute(cls, idea, width, height, length, provider, claude_model, claude_effort, sound, music, camera, motion,
                dialogue, enhance, seed, temperature=0.6, max_tokens=1400, first_frame=None, last_frame=None,
                llm=None, character_refs=None, reference_notes="", prompt_format="auto", enabled=True,
                example_audio=None, example_video=None, example_caption=None, example_swap=None) -> io.NodeOutput:
        # first, so a failure before the first real stage shows as one, not as the last run's report
        progress.say(cls, "starting")
        if not enabled:
            return io.NodeOutput(ExecutionBlocker(None), ExecutionBlocker(None), ui=ui.PreviewText(WRITER_OFF))
        ref_names = _ref_names(character_refs)
        refs = [character_refs[name] for name in ref_names]
        finished = _finished(idea, False) or _finished(idea, True)
        # A pasted prompt or enhance off still uses the user's own text, regardless of the selected provider.
        included = provider == example_prompt.PROVIDER and enhance and not finished
        local_key = None
        if provider == PROVIDERS[1] and enhance and not finished:
            local_key = cls._local_key(idea, refs, prompt_format, width, height, length, sound, music, camera, motion,
                                       dialogue, seed, temperature, max_tokens, first_frame, last_frame, reference_notes)
        if included:
            progress.say(cls, "checking the scene against the included prompt")
            prompt = example_prompt.read(first_frame, last_frame, ref_names, length, example_audio=example_audio,
                                         example_video=example_video, example_caption=example_caption, example_swap=example_swap,
                                         hidden=getattr(cls, "hidden", None), idea=idea, dialogue=dialogue,
                                         camera=camera, motion=motion, sound=sound, music=music,
                                         reference_notes=reference_notes, prompt_format=prompt_format)
        if refs or prompt_format == "ref2va":
            return cls._execute_ref(idea, width, height, length, provider, claude_model, claude_effort, sound, music,
                                    camera, motion, dialogue, enhance, seed, temperature, max_tokens, first_frame, llm,
                                    refs, reference_notes, ref_names, last_frame is not None, prompt if included else None,
                                    local_key)
        mode = context_ir.task_mode(first_frame is not None, last_frame is not None)
        seconds = length / FPS
        local = provider == PROVIDERS[1] and enhance and not finished
        lines = _local_lines(dialogue) if local else context_ir.parse_dialogue(dialogue)
        notes = []
        if _finished(idea, True):
            raise ValueError("this is a finished ref2va prompt (it has subject_definitions:), but no character "
                             "references are connected; connect them, or set prompt_format to ref2va")
        if not enhance and not idea.strip():
            raise ValueError("idea is empty: write the scene, or paste a finished prompt")
        if enhance and not finished and music.strip() and not context_ir.SOUND_MODES[sound]["music"]:
            notes.append("- music is set, but sound is '%s', so it isn't used" % sound)
        if included:
            fields = context_ir.parse_fields(prompt)
            notes.append("Used the included example prompt. No API call or local LLM needed.")
        elif finished or not enhance:
            fields = context_ir.parse_fields(idea)
            notes.append(_as_written_note(finished, dialogue, music, camera, motion))
            if mode == "t2va" and (context_ir._ALIGN_RE.search(idea) or "Picture 1" in idea):
                notes.append("- the prompt refers to Picture 1, but no frame is connected, so it runs as text-to-video "
                             "without its alignment line; connect the frame the video starts from to first_frame")
        else:
            if not idea.strip() and mode == "t2va":
                raise ValueError("idea is empty and no frame is connected: describe the scene in idea")
            from . import llm_claude
            claude = provider == PROVIDERS[0]
            # the request itself is part of the key, so a cached prompt goes stale when the writer's rules change
            request = (context_ir.system_prompt(True),
                       context_ir.user_message(idea, mode, seconds, length, width, height, sound, music, camera, motion,
                                               lines, structured=True),
                       llm_claude.IR_SCHEMA,
                       [label for label, _ in cls._images(mode, first_frame, last_frame)]) if claude else None
            key = _prompt_key("base", request, idea, mode, length, width, height, sound, music, camera, motion, dialogue,
                              seed, provider, claude_model, claude_effort, first_frame, last_frame) if claude else local_key
            cached = _recall(key) if key else None
            if cached is not None:
                fields, note = cached
                notes.append(note + (CLAUDE_REUSED if claude else LOCAL_REUSED))
            elif claude:
                progress.say(cls, "writing the prompt with Claude")
                fields, usage = cls._claude(request, mode, first_frame, last_frame, claude_model, claude_effort)
                notes.append(usage)
                _remember(key, fields, usage)
            else:
                if llm is None:
                    raise ValueError(NO_LLM)
                system, user = context_ir.system_prompt(False), context_ir.user_message(
                    idea, mode, seconds, length, width, height, sound, music, camera, motion, lines, structured=False)
                images = [img for _, img in cls._images(mode, first_frame, last_frame)]
                fields, written = _write_local(
                    cls, lambda s: cls._local(llm, system, user, images, s, temperature, max_tokens), context_ir,
                    "integrated_multimodal_description", lines, seed, temperature)
                notes += written
                if key:
                    _remember(key, fields, "local LLM")
        notes += _missing_sound(fields, sound, not enhance and not finished)
        fields, changed = _enforce_sound(fields, sound)
        notes += changed
        if lines and enhance and not finished:
            notes.append(_dialogue_note(lines))
        prompt = context_ir.assemble(fields, mode, seconds)
        # a finished prompt has its own lines, so it isn't checked for the ones still in dialogue
        warnings = context_ir.lint(prompt, mode, seconds, sound, None if finished else lines)
        warnings = _as_written(warnings, finished) if finished or not enhance else \
            warnings + _dialogue_advice(warnings, provider)
        report = "\n".join(["%s (%s), %.3f s, sound: %s" % (TASK_NAMES[mode], mode, seconds, sound)]
                           + notes + ["- " + w for w in warnings])
        return io.NodeOutput(prompt, report, ui=ui.PreviewText(report))

    @classmethod
    def _execute_ref(cls, idea, width, height, length, provider, claude_model, claude_effort, sound, music, camera, motion,
                     dialogue, enhance, seed, temperature, max_tokens, first_frame, llm, refs, reference_notes,
                     ref_names=(), has_last=False, included_prompt=None, local_key=None):
        from . import ref_ir
        finished = _finished(idea, True)
        if first_frame is None:
            raise ValueError("the ref2va format needs first_frame connected (it becomes <Picture 1>)"
                             if refs else "prompt_format is ref2va, which needs first_frame connected (it becomes "
                             "<Picture 1>); set prompt_format to auto for a prompt without references")
        seconds = length / FPS
        local = provider == PROVIDERS[1] and enhance and not finished
        lines = _local_lines(dialogue) if local else context_ir.parse_dialogue(dialogue)
        images = [("<Picture 1> (exact first frame):", first_frame[:1])] + \
                 [("<Picture %d> (identity reference):" % (i + 2), r[:1]) for i, r in enumerate(refs)]
        notes = []
        if _finished(idea, False) and not _finished(idea, True):
            raise ValueError("this is a finished image-to-video prompt, but %s; the ref2va model needs a prompt with "
                             "subject_definitions:. Disconnect the references and set prompt_format to auto, or write "
                             "the idea in your own words" % ("character references are connected" if refs
                                                             else "prompt_format is ref2va"))
        if not enhance and not idea.strip():
            raise ValueError("idea is empty: write the scene, or paste a finished prompt")
        if enhance and not finished and music.strip() and not context_ir.SOUND_MODES[sound]["music"]:
            notes.append("- music is set, but sound is '%s', so it isn't used" % sound)
        if included_prompt is not None:
            fields = ref_ir.parse_fields(included_prompt)
            notes.append("Used the included example prompt. No API call or local LLM needed.")
        elif finished or not enhance:
            fields = ref_ir.parse_fields(idea)
            notes.append(_as_written_note(finished, dialogue, music, camera, motion))
        else:
            claude = provider == PROVIDERS[0]
            user = ref_ir.user_message(idea, seconds, length, width, height, len(refs), reference_notes, sound, music,
                                       camera, motion, lines, structured=claude)
            system = ref_ir.system_prompt(claude)
            key = _prompt_key("ref", system, user, ref_ir.SCHEMA, [label for label, _ in images], idea, length,
                              width, height, sound, music, camera, motion, dialogue, seed, provider, claude_model,
                              claude_effort, reference_notes, first_frame, *refs) if claude else local_key
            cached = _recall(key) if key else None
            if cached is not None:
                fields, note = cached
                notes.append(note + (CLAUDE_REUSED if claude else LOCAL_REUSED))
            elif claude:
                from . import llm_claude
                progress.say(cls, "writing the prompt with Claude")
                try:
                    fields, usage = llm_claude.write_ir(system, user, images, claude_model,
                                                        claude_effort, schema=ref_ir.SCHEMA)
                except llm_claude.ClaudeError as e:
                    raise RuntimeError("Context-IR: %s" % e) from e
                notes.append(usage)
                _remember(key, fields, usage)
            else:
                if llm is None:
                    raise ValueError(NO_LLM)
                fields, written = _write_local(
                    cls, lambda s: cls._local(llm, system, user, [img for _, img in images], s, temperature,
                                              max(max_tokens, 2000)), ref_ir, "detailed_description", lines, seed, temperature)
                notes += written
                if key:
                    _remember(key, fields, "local LLM")
        notes += _missing_sound(fields, sound, not enhance and not finished)
        fields, changed = _enforce_sound(fields, sound)
        notes += changed
        if lines and enhance and not finished:
            notes.append(_dialogue_note(lines))
        mapping = ["%s becomes <Picture %d>, because a slot before it is empty" % (name, i + 2)
                   for i, name in enumerate(ref_names) if name != "picture_%d" % (i + 2)]
        if has_last:
            notes.append("- last_frame is ignored: the ref2va format has no last frame")
        prompt = ref_ir.assemble(fields)
        warnings = ref_ir.lint(prompt, seconds, len(refs), sound, None if finished else lines)
        warnings = _as_written(warnings, finished) if finished or not enhance else \
            warnings + _dialogue_advice(warnings, provider)
        report = "\n".join(["image + references to video (ref2va), first frame + %d reference%s, %.3f s, sound: %s"
                            % (len(refs), "" if len(refs) == 1 else "s", seconds, sound)]
                           + mapping + notes + ["- " + w for w in warnings])
        return io.NodeOutput(prompt, report, ui=ui.PreviewText(report))

    @staticmethod
    def _images(mode, first_frame, last_frame):
        labels = {"i2va": ["<Picture 1> (first frame):"], "fl2va": ["Picture 1 (first frame):", "Picture 2 (last frame):"],
                  "l2va": ["<Picture 1> (last frame):"], "t2va": []}[mode]
        frames = [x[:1] for x in (first_frame, last_frame) if x is not None]
        return list(zip(labels, frames))

    @classmethod
    def _claude(cls, request, mode, first_frame, last_frame, model, effort):
        from . import llm_claude
        system, user = request[:2]
        try:
            return llm_claude.write_ir(system, user, cls._images(mode, first_frame, last_frame), model, effort)
        except llm_claude.ClaudeError as e:
            raise RuntimeError("Context-IR: %s" % e) from e

    @staticmethod
    def _local(llm, system, user, images, seed, temperature, max_tokens):
        from comfy_extras.nodes_textgen import TextGenerateV2

        if temperature > 0:
            sampling = {"sampling_mode": "on", "temperature": temperature, "top_k": 64, "top_p": 0.95, "min_p": 0.05,
                        "repetition_penalty": 1.05, "presence_penalty": 0.0, "seed": seed}
        else:
            sampling = {"sampling_mode": "off"}
        out = TextGenerateV2.execute(
            clip=llm, prompt=user, max_length=max_tokens, sampling_mode=sampling, thinking=False,
            use_default_template=True, system_prompt=system,
            images={"image%d" % (i + 1): img for i, img in enumerate(images)} or None)
        return out.args[0]


def _encode_audio(audio_vae, audio, audio_t):
    """AUDIO -> H3 audio latent [1, 32, 2, audio_t]. The waveform is cut to the video's length before encoding, so a
    long track isn't encoded whole, and a short one is padded with silence that is encoded too (a zero latent isn't
    silence)."""
    import comfy.audio
    from comfy_extras.nodes_minimax_h3 import AUDIO_LATENT_FPS
    wav, sr = audio["waveform"][0].float(), int(audio["sample_rate"])
    wav = wav.repeat(2, 1) if wav.shape[0] == 1 else wav[:2]  # the H3 audio VAE is stereo
    wav = wav[:, :math.ceil(audio_t / AUDIO_LATENT_FPS * sr)]
    vae_sr = int(getattr(audio_vae, "audio_sample_rate", 32000))
    if sr != vae_sr and wav.shape[1]:
        wav = comfy.audio.resample(wav, sr, vae_sr)
    n = round(audio_t / AUDIO_LATENT_FPS * vae_sr)  # whole latent frames, so the VAE neither pads nor crops
    wav = torch.nn.functional.pad(wav, (0, max(0, n - wav.shape[1])))[:, :n]
    return audio_vae.encode(wav[None].movedim(1, -1))[..., :audio_t]


def _first_frame_latent(cond):
    for kf in cond[0][1].get("minimax_keyframes", []):
        if kf["resolved_frame_index"] == 0 and kf.get("latent") is not None:
            return kf["latent"]
    return None


def _video_mask(latent, video):
    """The latent's own strength mask (nested or plain), when it fits the video: the same frames and size, and a batch
    and channel count of 1 or the video's. A mask that is all ones after frame 0 with frame 0 all 0 or all 1 isn't one:
    that is Frames to AV Latent's without strength, or an earlier pass's frame-0 lock. None otherwise."""
    prev = latent.get("noise_mask")
    m = prev.tensors[0] if getattr(prev, "is_nested", False) else prev
    if not isinstance(m, torch.Tensor) or m.dim() != 5 or tuple(m.shape[2:]) != tuple(video.shape[2:]):
        return None
    if m.shape[0] not in (1, video.shape[0]) or m.shape[1] not in (1, video.shape[1]):
        return None
    rest_full = bool((m[:, :, 1:] >= 1).all())
    first = m[:, :, :1]
    if rest_full and (bool((first >= 1).all()) or bool((first <= 0).all())):
        return None
    return m


def _with_masks(latent, video, audio, lock_z, freeze_audio):
    """Write the locked first frame into the video stream and build the nested denoise mask
    (0 = keep: frame 0 when locked, the whole audio stream when frozen). A video mask already on the latent at the same
    size, such as Frames to AV Latent's strength, is kept and the lock is written into it."""
    video = video.clone()
    prev_v = _video_mask(latent, video)
    regional = prev_v is not None
    if regional:
        vmask = prev_v.to(device=video.device, dtype=torch.float32).clone()
    else:
        vmask = torch.ones((1, 1) + tuple(video.shape[2:]), dtype=torch.float32, device=video.device)
    if lock_z is not None:
        video[:, :, :1] = lock_z[:, :, :1].to(video)
        vmask[:, :, 0] = 0.0
    amask = (torch.zeros_like if freeze_audio else torch.ones_like)(audio, dtype=torch.float32)
    out = dict(latent)
    out["samples"] = comfy.nested_tensor.NestedTensor((video, audio))
    out.pop("noise_mask", None)
    if lock_z is not None or freeze_audio or regional:
        out["noise_mask"] = comfy.nested_tensor.NestedTensor((vmask, amask))
    return out


NO_DRIVE_VAE = "drive_audio needs the H3 audio VAE connected to audio_vae"


class H3ProImageToVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProImageToVideo",
            display_name="Image to Video (H3 Pro)",
            category=CATEGORY,
            search_aliases=["minimax h3 pro", "i2v", "first frame", "last frame", "text to video", "audio drive"],
            description="The stock MiniMax H3 Image to Video conditioning, plus a latent-locked first frame, the first-frame "
                        "conditioning strength, and optional audio drive (your audio locked into the latent so the video is "
                        "generated to match it).",
            inputs=[
                io.Clip.Input("clip", tooltip="The H3 text encoder, qwen3vl_32b_minimax_h3 (CLIPLoader, type minimax)."),
                io.Vae.Input("vae", tooltip="The H3 video VAE."),
                io.String.Input("prompt", multiline=True, force_input=True, tooltip="From Context-IR Prompt."),
                io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=GRID, force_input=True,
                             tooltip="From Canvas & Timing."),
                io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=GRID, force_input=True,
                             tooltip="From Canvas & Timing."),
                io.Int.Input("length", default=124, min=5, max=3600, force_input=True,
                             tooltip="Frame count, from Canvas & Timing."),
                io.Image.Input("first_frame", optional=True,
                               tooltip="The first frame from Canvas & Timing. Without frames this is text to video."),
                io.Image.Input("last_frame", optional=True, tooltip="The last frame from Canvas & Timing."),
                io.Audio.Input("drive_audio", optional=True,
                               tooltip="Optional soundtrack (speech, song) that drives the video: it is locked into the "
                                       "latent and kept as the clip's audio, so mouths and motion follow it. Starts at 0:00; "
                                       "trim it to the clip first. Needs audio_vae. Describe the speech in the prompt."),
                io.Vae.Input("audio_vae", optional=True, tooltip="The H3 audio VAE, needed for drive_audio."),
                io.Boolean.Input("lock_first_frame", default=True,
                                 tooltip="Also place the encoded first frame in the target latent and keep it out of "
                                         "denoising (H3's native denoise-mask path). The video then starts on exactly "
                                         "your image instead of a re-generated copy of it."),
                io.Float.Input("first_frame_strength", default=0.999, min=0.9, max=1.0, step=0.001, advanced=True,
                               tooltip="Clean share of the keyframe condition rows (the model's trained value is 0.999). "
                                       "Lower lets a soft or compressed image drift toward the prompt."),
            ],
            outputs=[io.Conditioning.Output(display_name="positive", tooltip="To the guider (BasicGuider)."),
                     io.Latent.Output(tooltip="The joint audio-video latent to sample.")],
        )

    @classmethod
    def validate_inputs(cls, drive_audio=_UNSET, audio_vae=_UNSET):
        """Called when Run is pressed. A connected input is None here, since nothing has run yet."""
        return NO_DRIVE_VAE if drive_audio is None and audio_vae is _UNSET else True

    @classmethod
    def execute(cls, clip, vae, prompt, width, height, length, lock_first_frame, first_frame_strength=0.999,
                first_frame=None, last_frame=None, drive_audio=None, audio_vae=None) -> io.NodeOutput:
        if drive_audio is not None and audio_vae is None:
            raise ValueError(NO_DRIVE_VAE)
        cond, latent = MiniMaxH3ImageToVideo.execute(clip, vae, prompt, width, height, length,
                                                     first_frame=first_frame, last_frame=last_frame).args
        if abs(first_frame_strength - 0.999) > 1e-6:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_visual_cond_noise_aug": first_frame_strength})
        video, audio = latent["samples"].tensors
        if drive_audio is not None:
            audio = _encode_audio(audio_vae, drive_audio, audio.shape[-1]).to(audio)
        # the stock node already encoded the first frame as a one-frame causal latent, which is what the target's
        # first latent frame decodes to
        lock_z = _first_frame_latent(cond) if lock_first_frame and first_frame is not None else None
        lines = [{"i2va": "image to video", "fl2va": "first and last frame", "l2va": "last frame",
                  "t2va": "text to video"}[context_ir.task_mode(first_frame is not None, last_frame is not None)]
                 + (", first frame locked" if lock_z is not None else "")]
        if "subject_definitions:" in prompt:
            lines.append("- this is a ref2va prompt (it has subject_definitions:); use Image + References to Video with the "
                         "ref2va model")
        written_for = context_ir.prompt_mode(prompt)
        connected = context_ir.task_mode(first_frame is not None, last_frame is not None)
        if written_for is None and "subject_definitions:" not in prompt:
            lines.append("- the prompt isn't in the Context-IR format; run it through Context-IR Prompt (with enhance off "
                         "it only formats it)")
        if written_for and written_for != connected:
            names = {"i2va": "a first frame", "fl2va": "first and last frame", "l2va": "a last frame",
                     "t2va": "text to video"}
            here = {"i2va": "only first_frame is", "fl2va": "first_frame and last_frame are", "l2va": "only last_frame is",
                    "t2va": "no frame is"}[connected]
            lines.append("- the prompt was written for %s, but %s connected here; connect the same frames as on "
                         "Context-IR Prompt" % (names[written_for], here))
        if lock_first_frame and first_frame is None and last_frame is not None:
            lines.append("- lock_first_frame is on, but only last_frame is connected, so nothing is locked")
        if drive_audio is not None:
            got = drive_audio["waveform"].shape[-1] / float(drive_audio["sample_rate"])
            seconds = align_frame_count(max(5, length)) / FPS
            if abs(got - seconds) > 0.05:
                lines.append("- drive_audio is %.2f s; %s to the clip's %.2f s" % (
                    got, "padded with silence" if got < seconds else "cut", seconds))
            else:
                lines.append("drive_audio %.2f s, locked" % got)
        return io.NodeOutput(cond, _with_masks(latent, video, audio, lock_z, drive_audio is not None),
                             ui=ui.PreviewText("\n".join(lines)))



class H3ProHiResPass(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProHiResPass",
            display_name="Hi-Res Pass (H3 Pro)",
            category=CATEGORY,
            search_aliases=["minimax h3 pro", "hires fix", "upscale", "second pass", "refine"],
            description="Prepares the second (hi-res) pass from the upscaled pass-1 latent: re-encodes the keyframes at the "
                        "new size (H3 places keyframe rows on the target's spatial grid), re-locks the first frame, and "
                        "freezes pass 1's audio so only the picture is refined. The text conditioning is reused, so the "
                        "Qwen3-VL encoder doesn't run again.",
            inputs=[
                io.Conditioning.Input("positive", lazy=True, tooltip="Pass 1's conditioning."),
                io.Vae.Input("vae", lazy=True, tooltip="The H3 video VAE."),
                io.Latent.Input("samples", lazy=True, tooltip="The upscaled AV latent (MiniMax H3 Latent Upscale With Model)."),
                io.Image.Input("first_frame", optional=True, lazy=True,
                               tooltip="The first frame fitted at the hi-res size: Hi-Res Size's hires_first_frame."),
                io.Image.Input("last_frame", optional=True, lazy=True,
                               tooltip="The last frame fitted at the hi-res size: Hi-Res Size's hires_last_frame. "
                                       "Used only when pass 1's Image to Video has a last frame too."),
                io.Boolean.Input("lock_first_frame", default=True,
                                 tooltip="Keep the hi-res first frame out of denoising, so the video still starts on "
                                         "exactly your image. Needs first_frame connected here and on pass 1. Match pass "
                                         "1's lock: Image to Video locks by default, Image + References to Video doesn't. "
                                         "A strength mask on the latent is kept, unless all it does is hold the whole "
                                         "first frame, which looks the same as pass 1's lock; turn this on, with "
                                         "first_frame connected, to keep frame 0 then."),
                io.Boolean.Input("freeze_audio", default=True,
                                 tooltip="Keep pass 1's audio exactly; the hi-res pass only refines the picture."),
                io.Boolean.Input("enabled", default=True,
                                 tooltip="Off: skips the latent upscaler and blocks everything downstream of this node "
                                         "(the hi-res sampler, decode, and save) so only pass 1 runs and saves."),
            ],
            outputs=[io.Conditioning.Output(display_name="positive", tooltip="To the guider (BasicGuider)."),
                     io.Latent.Output(tooltip="The joint audio-video latent to sample.")],
        )

    @classmethod
    def check_lazy_status(cls, lock_first_frame=True, freeze_audio=True, enabled=True,
                          positive=_UNSET, vae=_UNSET, samples=_UNSET,
                          first_frame=_UNSET, last_frame=_UNSET):
        if not enabled:
            return []
        return [name for name, val in (("positive", positive), ("vae", vae), ("samples", samples),
                                       ("first_frame", first_frame), ("last_frame", last_frame)) if val is None]

    @classmethod
    def execute(cls, positive=None, vae=None, samples=None, lock_first_frame=True, freeze_audio=True,
                first_frame=None, last_frame=None, enabled=True) -> io.NodeOutput:
        if not enabled:
            return io.NodeOutput(ExecutionBlocker(None), ExecutionBlocker(None),
                                 ui=ui.PreviewText("hi-res pass is off"))
        s = samples["samples"]
        if not getattr(s, "is_nested", False):
            raise ValueError("Hi-Res Pass expects the joint MiniMax H3 AV latent: connect MiniMax H3 Latent Upscale With "
                             "Model's output to samples")
        video, audio = s.tensors
        lat_t, lat_h, lat_w = video.shape[2:]
        last_index = sum((1, 4, 4, 4, 4)[k % 5] for k in range(lat_t)) - 1

        resized = []

        def encode(image, name):
            image = image[:1, ..., :3]
            if (image.shape[2], image.shape[1]) != (lat_w * 16, lat_h * 16):
                iw, ih, w, h = image.shape[2], image.shape[1], lat_w * 16, lat_h * 16
                if abs(iw / ih - w / h) > 0.02:
                    resized.append("- %s is %dx%d but the upscaled latent is %dx%d, another shape, so it was cropped and "
                                   "resized; wire Hi-Res Size's hires_width and hires_height into MiniMax H3 Latent "
                                   "Upscale With Model, and its hires_%s here" % (name, iw, ih, w, h, name))
                elif iw > w:
                    resized.append("- %s is %dx%d but the latent is only %dx%d, so the hi-res pass runs below the hi-res "
                                   "size; wire Hi-Res Size's hires_width and hires_height into MiniMax H3 Latent "
                                   "Upscale With Model" % (name, iw, ih, w, h))
                else:
                    resized.append("- %s is %dx%d, resized to %dx%d; connect Hi-Res Size's hires_%s to keep the "
                                   "photo's detail" % (name, iw, ih, w, h, name))
                image = fit_image(image, lat_w * 16, lat_h * 16, FITS[0])
            return vae.encode(image)

        keyframes = []
        replaced_first = replaced_last = False
        for kf in positive[0][1].get("minimax_keyframes", []):
            kf = dict(kf)
            if kf.get("latent") is not None:
                if kf["resolved_frame_index"] == 0 and first_frame is not None:
                    kf["latent"] = encode(first_frame, "first_frame")
                    replaced_first = True
                elif kf["resolved_frame_index"] == last_index and last_frame is not None:
                    kf["latent"] = encode(last_frame, "last_frame")
                    replaced_last = True
                elif tuple(kf["latent"].shape[-2:]) != (lat_h, lat_w):
                    which = "first" if kf["resolved_frame_index"] == 0 else (
                        "last" if kf["resolved_frame_index"] == last_index else None)
                    fix = ("connect Hi-Res Size's hires_%s_frame to %s_frame on this node" % (which, which) if which
                           else "connect that keyframe's image at the hi-res size")
                    raise ValueError("pass 1 has a keyframe at frame %d (%dx%d latent pixels), but the hi-res pass is "
                                     "%dx%d; %s" % (kf["resolved_frame_index"], kf["latent"].shape[-1],
                                                    kf["latent"].shape[-2], lat_w, lat_h, fix))
            keyframes.append(kf)
        if keyframes:
            positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})
        lock_z = _first_frame_latent(positive) if lock_first_frame and first_frame is not None else None
        strength = _video_mask(samples, video) is not None
        frame0 = ("first frame locked" if lock_z is not None else
                  "first frame as the strength mask has it" if strength else "first frame free")
        info = "%dx%d, %s, %s" % (lat_w * 16, lat_h * 16, frame0, "audio frozen" if freeze_audio else "audio regenerated")
        if strength:
            resized.append("kept the latent's own strength mask")
        info = "\n".join([info] + resized)
        if last_frame is not None and not replaced_last:
            info += ("\n- last_frame is connected, but pass 1's conditioning has no last frame to replace, so it isn't "
                     "used; connect the same image to last_frame on Image to Video and Context-IR Prompt")
        ref2va = bool(positive[0][1].get("minimax_refs"))
        if first_frame is not None and not replaced_first:
            info += ("\n- first_frame is connected, but pass 1's conditioning has no first frame to replace, so it isn't "
                     "used; " + ("turn on anchor_first_frame on Image + References to Video" if ref2va else
                                 "connect the same image to first_frame on Image to Video"))
        if ref2va and lock_z is not None:
            info += ("\n- lock_first_frame is on after a ref2va pass 1, which runs unlocked by default; turn it off here "
                     "unless pass 1 locks too")
        return io.NodeOutput(positive, _with_masks(samples, video, audio, lock_z, freeze_audio), ui=ui.PreviewText(info))


class H3ProReferenceImageToVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProReferenceImageToVideo",
            display_name="Image + References to Video (H3 Pro)",
            category=CATEGORY,
            search_aliases=["minimax h3 pro", "ref2va", "reference", "character", "identity"],
            description="Character-consistent image-to-video for the ref2va checkpoint: the first frame is <Picture 1> "
                        "(the exact start, also anchored as a frame-0 keyframe, and optionally latent-locked) and the character references "
                        "are <Picture 2>, <Picture 3>... (identity through cuts, close-ups and new angles). Use with a "
                        "Context-IR prompt that has the same references connected.",
            inputs=[
                io.Clip.Input("clip", tooltip="The H3 text encoder, qwen3vl_32b_minimax_h3 (CLIPLoader, type minimax)."),
                io.Vae.Input("vae", tooltip="The H3 video VAE."),
                io.String.Input("prompt", multiline=True, force_input=True, tooltip="From Context-IR Prompt."),
                io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=GRID, force_input=True,
                             tooltip="From Canvas & Timing."),
                io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=GRID, force_input=True,
                             tooltip="From Canvas & Timing."),
                io.Int.Input("length", default=124, min=5, max=3600, force_input=True,
                             tooltip="Frame count, from Canvas & Timing."),
                io.Image.Input("first_frame", tooltip="The first frame from Canvas & Timing; it is <Picture 1>, and the "
                                                           "slots picture_2... below are <Picture 2>..."),
                io.Autogrow.Input("character_refs", optional=True, template=io.Autogrow.TemplateNames(
                    input=io.Image.Input("ref", tooltip="Character identity reference, <Picture N> in the prompt; "
                                                        "connect the same one as on Context-IR Prompt's slot of this name."),
                    names=CHARACTER_SLOTS, min=0)),
                io.Combo.Input("ref_image_size", options=["match", "max"], default="match",
                               tooltip="match: references scaled down to the video's pixel area. max: up to a 2048 px short "
                                       "edge for the strongest identity, several times slower (reference tokens ride "
                                       "through every step)."),
                io.Boolean.Input("anchor_first_frame", default=True,
                                 tooltip="Also pin the first frame to frame 0 as a keyframe (exact composition), on top of "
                                         "it being <Picture 1>."),
                io.Boolean.Input("lock_first_frame", default=False,
                                 tooltip="Keep the encoded first frame out of denoising. Off by default here: ref2va follows "
                                         "the frame-0 anchor less tightly than fl2va, and a locked frame can pop against "
                                         "frame 1."),
            ],
            outputs=[io.Conditioning.Output(display_name="positive", tooltip="To the guider (BasicGuider)."),
                     io.Latent.Output(tooltip="The joint audio-video latent to sample.")],
        )

    @classmethod
    def execute(cls, clip, vae, prompt, width, height, length, first_frame, ref_image_size, anchor_first_frame,
                lock_first_frame, character_refs=None) -> io.NodeOutput:
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo
        refs = {"ref_image_0": first_frame[:1]}
        for i, r in enumerate(_ordered_refs(character_refs)):
            refs["ref_image_%d" % (i + 1)] = r[:1]
        # Reuse ref_image_0's VAE latent when first_frame already matches the canvas; otherwise encode the
        # fitted keyframe before MiniMaxH3ReferenceToVideo so the video VAE runs consecutively instead of
        # swapping back onto the GPU after Qwen3-VL-32B.
        need_z = anchor_first_frame or lock_first_frame
        z = None
        same_size = (first_frame.shape[2], first_frame.shape[1]) == (width, height)
        if need_z and not same_size:
            z = vae.encode(fit_image(first_frame, width, height, FITS[0]))
        cond, latent = MiniMaxH3ReferenceToVideo.execute(clip, prompt, width, height, length, ref_image_size=ref_image_size,
                                                         vae=vae, ref_images=refs).args
        video, audio = latent["samples"].tensors
        if need_z and z is None:
            ref_blocks = cond[0][1].get("minimax_refs") or []
            if ref_blocks and tuple(ref_blocks[0]["latent"].shape[-2:]) == (height // 16, width // 16):
                z = ref_blocks[0]["latent"]
            else:
                z = vae.encode(first_frame[:1, ..., :3])
        if anchor_first_frame:
            keyframes = list(cond[0][1].get("minimax_keyframes", [])) + [{"resolved_frame_index": 0, "latent": z}]
            cond = node_helpers.conditioning_set_values(cond, {"minimax_keyframes": keyframes})
        n_images = len(refs)
        info = ("first frame only (<Picture 1>), no character references" if n_images == 1 else
                "first frame + %d reference%s (<Picture 1> to <Picture %d>)" % (n_images - 1, "" if n_images == 2 else "s",
                                                                               n_images))
        cited = [int(k) for k in re.findall(r"<Picture (\d+)>", prompt)]
        if cited and max(cited) != n_images:
            info += ("\n- the prompt cites up to <Picture %d>, but %d images are connected; connect the same references, "
                     "in the same order, as on Context-IR Prompt" % (max(cited), n_images))
        if "subject_definitions:" not in prompt:
            info += ("\n- the prompt isn't in the ref2va format (no subject_definitions:); set prompt_format to ref2va on "
                     "Context-IR Prompt")
        return io.NodeOutput(cond, _with_masks(latent, video, audio, z if lock_first_frame else None, False),
                             ui=ui.PreviewText(info))


def _ref_names(refs):
    """The connected autogrow slots, in slot order, e.g. ['picture_2', 'picture_3']."""
    if not refs:
        return []
    return sorted((n for n in refs if refs[n] is not None), key=lambda n: int(n.rsplit("_", 1)[-1]))


def _ordered_refs(refs):
    """Autogrow dict {'picture_2': image, 'picture_5': image, ...} -> images in slot order, empty slots dropped."""
    if not refs:
        return []
    return [refs[n] for n in _ref_names(refs)]


PRESETS = {
    "Quality: 30 steps": {"steps": 30, "sampler": "res_multistep", "shift": (12.0, 3.0), "lora": False},
    "Reference: 50 steps Euler (MiniMax default)": {"steps": 50, "sampler": "euler", "shift": (12.0, 3.0), "lora": False},
    "Draft: 20 steps (stock template)": {"steps": 20, "sampler": "res_multistep", "shift": (12.0, 3.0), "lora": False},
    "Turbo LoRA 768p: 8 steps, shift 6/3": {"steps": 8, "sampler": "euler", "shift": (6.0, 3.0), "lora": True},
    "Turbo LoRA 544p: 8 steps, shift 12/3": {"steps": 8, "sampler": "euler", "shift": (12.0, 3.0), "lora": True},
    "Hi-res pass: Turbo LoRA, 4 steps": {"steps": 4, "sampler": "res_multistep", "shift": (12.0, 3.0), "lora": True, "denoise": 0.3},
    "Hi-res pass: Euler, 12 steps": {"steps": 12, "sampler": "euler", "shift": (12.0, 3.0), "lora": False, "denoise": 0.3},
}


NO_TURBO_LORA = "the '%s' preset needs a Turbo LoRA selected in turbo_lora"


class H3ProSamplingPreset(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProSamplingPreset",
            display_name="Sampling Preset (H3 Pro)",
            category=CATEGORY,
            search_aliases=["minimax h3 pro", "sampler", "sigmas", "steps", "turbo lora", "shift"],
            description="Applies the flow shift (and Turbo LoRA) and builds the sampler and sigmas each H3 variant was "
                        "trained for. The released H3 weights are CFG-distilled: use BasicGuider, no negative prompt.",
            inputs=[
                io.Model.Input("model", tooltip="The H3 video model (UNETLoader)."),
                io.Combo.Input("preset", options=list(PRESETS), default=list(PRESETS)[0],
                               tooltip="Quality: the best results without a LoRA. Reference: MiniMax's own settings, "
                                       "slower. Draft: quick previews. Turbo LoRA: 8 steps with the LoRA in turbo_lora. "
                                       "Hi-res pass: the second pass on an upscaled latent, at shift 12/3 and denoise "
                                       "0.3 unless you set one; Turbo needs the LoRA, Euler runs without one."),
                io.Combo.Input("turbo_lora", options=["none"] + folder_paths.get_filename_list("loras"), default="none",
                               tooltip="Used only by the Turbo presets. Match the LoRA to the preset: 768p LoRAs were trained "
                                       "at shift 6/3, the 544p fl2v 8-step v1.0 at 12/3."),
                io.Float.Input("lora_strength", default=1.0, min=0.0, max=2.0, step=0.01,
                               tooltip="Strength of the Turbo LoRA. The step counts are made for 1.0."),
                io.Int.Input("steps", display_name="steps (0: preset)", default=0, min=0, max=200,
                             tooltip="0 uses the preset's step count."),
                io.Float.Input("denoise", display_name="denoise (0: preset)", default=0.0, min=0.0, max=1.0, step=0.01,
                               tooltip="0 uses the preset's denoise: 1.0, or 0.3 for the hi-res passes. Below 1: only the "
                                       "last steps of a longer schedule (like BasicScheduler), for refining an "
                                       "existing latent."),
                io.Combo.Input("scheduler", options=comfy.samplers.SCHEDULER_NAMES, default="simple", advanced=True,
                               tooltip="simple + the flow shift reproduces the reference sigma schedule."),
            ],
            outputs=[io.Model.Output(tooltip="The model with the flow shift (and Turbo LoRA), for the guider."),
                     io.Sampler.Output(tooltip="For SamplerCustomAdvanced."),
                     io.Sigmas.Output(tooltip="The schedule, for SamplerCustomAdvanced.")],
        )

    @classmethod
    def validate_inputs(cls, preset, turbo_lora):
        """Called when Run is pressed, because a hi-res pass's preset runs only after pass 1 has rendered. A connected
        input is None here. ComfyUI leaves checking a list to the method that names its input."""
        if preset is not None and preset not in PRESETS:
            return "there is no preset named %r; pick one from the list" % preset
        if turbo_lora not in (None, "none") and turbo_lora not in folder_paths.get_filename_list("loras"):
            return "%s isn't in ComfyUI/models/loras; pick the file in turbo_lora" % turbo_lora
        if turbo_lora == "none" and preset is not None and PRESETS[preset]["lora"]:
            return NO_TURBO_LORA % preset
        return True

    @classmethod
    def execute(cls, model, preset, turbo_lora, lora_strength, steps, denoise=0.0, scheduler="simple") -> io.NodeOutput:
        p = PRESETS[preset]
        if p["lora"]:
            if turbo_lora == "none":
                raise ValueError(NO_TURBO_LORA % preset)
            if lora_strength > 0:
                model = nodes.LoraLoaderModelOnly().load_lora_model_only(model, turbo_lora, lora_strength)[0]
        model = MiniMaxH3SigmaShift.execute(model, *p["shift"]).args[0]
        n = steps or p["steps"]
        denoise = denoise or p.get("denoise", 1.0)
        total = n if denoise >= 0.9999 else int(n / denoise)
        sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), scheduler, total).cpu()
        sigmas = sigmas[-(n + 1):]
        lora = ""
        if p["lora"] and lora_strength > 0:
            lora = ", LoRA %s" % turbo_lora + (" at %.2f" % lora_strength if abs(lora_strength - 1.0) > 1e-6 else "")
        info = "%s, %d steps, denoise %.2f, shift %g/%g%s" % (p["sampler"], n, denoise, p["shift"][0], p["shift"][1], lora)
        if not p["lora"] and turbo_lora != "none":
            info += "\n- turbo_lora is set, but this preset doesn't use a LoRA"
        elif p["lora"]:
            # the 768p Turbo LoRAs say 768p in their names; the 544p ones (fl2v 8-step v1.0) carry no size
            if "544p" in preset and "768p" in turbo_lora:
                info += "\n- turbo_lora is a 768p LoRA, but this preset is made for the 544p one"
            elif "544p" not in preset and not preset.startswith("Hi-res") and "768p" not in turbo_lora:
                info += "\n- turbo_lora isn't a 768p LoRA (its name has no 768p), but this preset is made for one"
        if p.get("denoise") and denoise >= 0.9999:
            info += "\n- denoise 1.0 redraws the whole picture in %d steps; a hi-res pass uses about 0.3" % n
        return io.NodeOutput(model, comfy.samplers.sampler_object(p["sampler"]), sigmas, ui=ui.PreviewText(info))


class MiniMaxH3ProExtension(ComfyExtension):
    async def get_node_list(self):
        from .accelerate import NODES as ACCEL_NODES
        from .refgen import NODES as REFGEN_NODES
        from .encode import NODES as ENCODE_NODES
        from .remake import NODES as REMAKE_NODES
        from .remake_prompt import NODES as REMAKE_PROMPT_NODES
        from .image_prompt import NODES as IMAGE_PROMPT_NODES
        from .race import NODES as RACE_NODES
        from .video import NODES as VIDEO_NODES
        return [H3ProCanvas, H3ProContextIR, H3ProImageToVideo, H3ProReferenceImageToVideo, H3ProHiResSize, H3ProHiResPass,
                H3ProSamplingPreset, *ACCEL_NODES, *REFGEN_NODES, *ENCODE_NODES, *REMAKE_NODES, *REMAKE_PROMPT_NODES, *IMAGE_PROMPT_NODES, *VIDEO_NODES,
                *RACE_NODES]


MIN_COMFYUI = (0, 45, 0)  # TextGenerateV2 (0.44), model_base.MiniMaxH3Image and picture_label (0.45); keep requires-comfyui in step


def old_comfyui(version):
    """The version string when it is older than MIN_COMFYUI, else None (also for a version it can't read)."""
    parts = re.findall(r"\d+", version or "")[:3]
    if len(parts) < 3:
        return None
    return version if tuple(int(p) for p in parts) < MIN_COMFYUI else None


def _warn_old_comfyui():
    try:
        from comfyui_version import __version__
    except ImportError:
        return
    if old_comfyui(__version__):
        logging.warning("MiniMax H3 Pro needs ComfyUI %s or newer, but this is ComfyUI %s. The local prompt writers, "
                        "Fast Sampling and Generate Character References will fail; update ComfyUI.",
                        ".".join(map(str, MIN_COMFYUI)), __version__)


async def comfy_entrypoint() -> MiniMaxH3ProExtension:
    _warn_old_comfyui()
    return MiniMaxH3ProExtension()
