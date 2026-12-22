"""H3-Image Prompt: MiniMax's H3-Image prompt expander (MiniMax-H3-Image-PE) run on Claude or a local LLM.

H3-Image was trained on long captions of the whole image, the kind its prompt expander writes. ComfyUI's template runs
the expander's task prompt on a generic local Qwen; this node runs the same task prompt on Claude, keeps each caption it
paid for, and turns the aspect ratio it picks into H3-Image canvas sizes for a draft and a hi-res pass.
"""

import json
import math
import re

from comfy_api.latest import io, ui

from . import example_prompt, guides, progress

CATEGORY = "MiniMax H3 Pro"
GRID = 32  # H3-Image's canvas multiple (CANVAS_MULTIPLE in comfy_extras.nodes_minimax_h3)
RATIOS = ["1:1", "5:4", "4:3", "3:2", "16:9", "21:9", "4:5", "3:4", "2:3", "9:16"]
AUTO = "auto (the LLM picks)"
# web/claude_settings.js shows only the selected provider's settings; see PROVIDERS in nodes.py
PROVIDERS = ["claude", "local LLM (llm input)"]
# the default of a lazy input that isn't connected: ComfyUI leaves an unconnected input out of check_lazy_status and
# passes None for a connected one that hasn't run yet, so only a connected input is worth asking for
_UNSET = object()
NATIVE_MP = 16.0   # H3-Image is native at about 16 MP; ComfyUI's template calls 4 to 20 MP its effective range
MAX_MP = 20.0

# words that set a canvas, which H3-Image renders as content (a "4K" badge) rather than obeying
_CANVAS_RE = re.compile(r"\b(?:\d+\s?k|uhd|aspect ratio|megapixels?|\d{3,5}\s?[x×]\s?\d{3,5}|resolution)\b", re.I)


def canvas(ratio, megapixels):
    """(width, height) for `ratio` ("3:2") at about `megapixels`, each side a multiple of 32."""
    rw, rh = (int(x) for x in ratio.split(":"))
    h = math.sqrt(megapixels * 1e6 * rh / rw)
    return max(GRID, round(h * rw / rh / GRID) * GRID), max(GRID, round(h / GRID) * GRID)


def scaled(width, height, scale):
    return max(GRID, round(width * scale / GRID) * GRID), max(GRID, round(height * scale / GRID) * GRID)


def user_message(task, idea, ratio):
    text = idea.strip()
    if ratio != AUTO:
        text += "\n\n(The aspect ratio is fixed at %s: compose the caption for it.)" % ratio
    return task.format(text)


def parse_reply(text):
    """The expander's JSON object from a local LLM's reply, which may wrap it in thinking, a code fence or prose with
    braces of its own. The last object with a non-blank caption wins. Thinking ends at its first </think>; a chat
    template can open it before the reply starts, so without <think> a reply that has nothing after the tag is read
    whole, which keeps a caption that merely mentions the tag."""
    if "<think>" in text:
        if "</think>" not in text:
            return None  # cut off while thinking: anything in it is a draft
        return _last_caption(text.split("</think>", 1)[1])
    if "</think>" in text:
        found = _last_caption(text.split("</think>", 1)[1])
        if found is not None:
            return found
    return _last_caption(text)


def _last_caption(text):
    decoder = json.JSONDecoder()
    found, pos = None, 0
    for start in [i for i, c in enumerate(text) if c == "{"]:
        if start < pos:
            continue  # inside an object already read: a nested dict never wins over its parent
        try:
            obj, pos = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        caption = obj.get("expanded_caption") if isinstance(obj, dict) else None
        if isinstance(caption, str) and caption.strip():
            found = obj
    return found


def lint(caption):
    warnings = []
    words = len(caption.split())
    if words < 60:
        warnings.append("the caption is %d words; H3-Image was trained on captions of a few hundred words and leaves "
                        "the rest of a 16 MP canvas to chance" % words)
    hits = sorted({m.group(0) for m in _CANVAS_RE.finditer(caption)})
    if hits:
        warnings.append("canvas words in the caption (%s): H3-Image may draw them instead of obeying them; the size "
                        "comes from width and height" % ", ".join(hits))
    return warnings


SCHEMA = {
    "type": "object",
    "properties": {"expanded_caption": {"type": "string"}, "aspect_ratio": {"type": "string", "enum": RATIOS}},
    "required": ["expanded_caption", "aspect_ratio"],
    "additionalProperties": False,
}


class H3ProImagePrompt(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from . import llm_claude
        return io.Schema(
            node_id="MiniMaxH3ProImagePrompt",
            display_name="H3-Image Prompt (H3 Pro)",
            category=CATEGORY,
            search_aliases=["minimax h3 pro", "h3-image", "text to image", "prompt expander", "prompt enhancer",
                            "caption", "claude"],
            description="Writes the long caption H3-Image was trained on from a short idea, with MiniMax's own prompt "
                        "expander instructions (MiniMax-H3-Image-PE, downloaded on first use) run on Claude or a local "
                        "LLM, and picks the aspect ratio. Gives the canvas for a draft and for a hi-res pass at that "
                        "ratio. Connect caption to MiniMax H3 Image Conditioning.",
            hidden=[io.Hidden.unique_id, io.Hidden.extra_pnginfo, io.Hidden.prompt],
            inputs=[
                io.String.Input("idea", multiline=True, default="",
                                placeholder="The picture, in your own words. Put text that must appear in the image in "
                                            "quotes.",
                                tooltip="The picture, in your own words, in any language. Text to render, names, counts "
                                        "and a stated style are kept exactly; everything else is filled in."),
                io.Combo.Input("aspect_ratio", options=[AUTO] + RATIOS, default=AUTO,
                               tooltip="auto: the LLM picks the ratio from the subject, like MiniMax's expander. A "
                                       "ratio here is fixed, and the caption is composed for it."),
                io.Float.Input("megapixels", default=4.0, min=1.0, max=MAX_MP, step=0.5,
                               tooltip="The draft's size (width and height). 4 MP renders about four times faster "
                                       "than H3-Image's native 16 MP, for trying seeds."),
                io.Float.Input("hires_scale", default=2.0, min=1.0, max=4.0, step=0.05,
                               tooltip="hires_width and hires_height are the draft's size times this: 2.0 takes a "
                                       "4 MP draft to H3-Image's native 16 MP. Past 20 MP is outside what the model "
                                       "was made for."),
                io.Combo.Input("provider", options=[*PROVIDERS, example_prompt.PROVIDER], default=PROVIDERS[0],
                               extra_dict={"h3pro_examples": example_prompt.IMAGE_SCENES},
                               tooltip="claude: Anthropic API (anthropic_api_key.txt in the ComfyUI user folder, "
                                       "ANTHROPIC_API_KEY, or ant auth login). local: the LLM connected to llm (only "
                                       "loaded when this is selected). Example 08 includes a caption for its 16:9 still."),
                io.Clip.Input("llm", optional=True, lazy=True,
                              tooltip="An LLM from CLIPLoader that works with Generate Text, e.g. qwen3vl_8b (type: "
                                      "stable_diffusion). Only loaded when provider is local and it hasn't written "
                                      "this caption yet."),
                io.Combo.Input("claude_model", options=llm_claude.MODELS, default=llm_claude.MODELS[0],
                               tooltip="Opus 5.6 writes the most accurate captions for a few cents each. Sonnet 5.6 comes "
                                       "next, ahead of Opus 5.5, at half the price. The report gives each caption's cost."),
                io.Combo.Input("claude_effort", options=llm_claude.EFFORTS, default="medium",
                               tooltip="How hard Claude thinks before writing. MiniMax runs its own expander at xhigh."),
                io.Boolean.Input("enhance", default=True,
                                 tooltip="Expand the idea with the LLM. Off: the idea is the caption, word for word "
                                         "(set aspect_ratio, or it is 1:1)."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff,
                             control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Change it for a different caption. With the same seed, idea and settings the node "
                                     "reuses the caption Claude or the local LLM already wrote (kept in ComfyUI/user/"
                                     "minimax_h3_pro/prompts/), also after a restart."),
                io.Float.Input("temperature", default=1.0, min=0.0, max=2.0, step=0.01,
                               tooltip="Local LLM only; MiniMax samples its expander at 1.0. 0 is greedy decoding."),
                io.Int.Input("max_tokens", default=4096, min=512, max=16384, tooltip="Local LLM only."),
            ],
            outputs=[io.String.Output(display_name="caption", tooltip="For the prompt of MiniMax H3 Image Conditioning."),
                     io.Int.Output(display_name="width", tooltip="The draft's width, at megapixels."),
                     io.Int.Output(display_name="height", tooltip="The draft's height, at megapixels."),
                     io.Int.Output(display_name="hires_width", tooltip="The hi-res pass's width (width x hires_scale)."),
                     io.Int.Output(display_name="hires_height", tooltip="The hi-res pass's height (height x hires_scale)."),
                     io.String.Output(display_name="report", tooltip="The ratio, sizes, cost and any warnings; also "
                                                                     "shown on the node after a run.")],
        )

    @classmethod
    def check_lazy_status(cls, provider=PROVIDERS[0], enhance=True, llm=_UNSET, **inputs):
        if provider != PROVIDERS[1] or not enhance or llm is not None:
            return []
        from .nodes import _recall
        key = cls._local_key(**inputs)
        return [] if key and _recall(key) else ["llm"]

    @classmethod
    def _local_key(cls, idea="", aspect_ratio=AUTO, seed=0, temperature=0.0, max_tokens=0, **_):
        """The cache key of the caption a local LLM writes, or None when the LLM isn't known (see _local_writer)."""
        from .nodes import _local_writer, _prompt_key
        writer = _local_writer(getattr(cls, "hidden", None))
        if writer is None:
            return None
        # the expander's instructions go in by their commit, so looking a caption up never downloads them
        return _prompt_key("h3image-local", writer, guides.IMAGE_PE_COMMIT, user_message("{}", idea, aspect_ratio), seed,
                           temperature, max_tokens)

    @classmethod
    def execute(cls, idea, aspect_ratio, megapixels, hires_scale, provider, claude_model, claude_effort, enhance, seed,
                temperature=1.0, max_tokens=4096, llm=None) -> io.NodeOutput:
        # first, so a failure before the first real stage shows as one, not as the last run's report
        progress.say(cls, "starting")
        from .nodes import CLAUDE_REUSED, LOCAL_REUSED, NO_LLM, _prompt_key, _recall, _remember
        if not idea.strip():
            raise ValueError("idea is empty: describe the picture")
        notes = []
        if not enhance:
            caption, ratio = idea.strip(), aspect_ratio
            if ratio == AUTO:
                ratio = "1:1"
                notes.append("- enhance is off and aspect_ratio is auto, so the canvas is 1:1; set aspect_ratio")
            notes.append("enhance is off: used your text as the caption, word for word")
        elif provider == example_prompt.PROVIDER:
            caption, ratio = example_prompt.read_caption(idea, aspect_ratio), aspect_ratio
            notes.append("Used the included example prompt for the keyframe. No API call or local LLM needed.")
        else:
            claude = provider == PROVIDERS[0]
            # the request itself is part of the key, so a cached caption goes stale when the request changes
            request = (guides.load_image_pe("system"),
                       user_message(guides.load_image_pe("task"), idea, aspect_ratio)) if claude else None
            key = _prompt_key("h3image", guides.IMAGE_PE_COMMIT, SCHEMA, request, idea, aspect_ratio, seed, provider,
                              claude_model, claude_effort) if claude else \
                cls._local_key(idea, aspect_ratio, seed, temperature, max_tokens)
            cached = _recall(key) if key else None
            if cached is not None:
                fields, note = cached
                notes.append(note + (CLAUDE_REUSED if claude else LOCAL_REUSED))
            elif claude:
                progress.say(cls, "writing the caption with Claude")
                fields, usage = cls._claude(request, aspect_ratio, claude_model, claude_effort)
                notes.append(usage)
                _remember(key, fields, usage)
            else:
                if llm is None:
                    raise ValueError(NO_LLM)
                progress.say(cls, "writing the caption with the local LLM")
                fields = cls._local(llm, idea, aspect_ratio, seed, temperature, max_tokens)
                if fields is None:
                    raise RuntimeError("H3-Image Prompt: the local LLM's reply had no caption (MiniMax's expander "
                                       "answers with a JSON object). Run it again with a new seed, raise max_tokens, "
                                       "or use a stronger model")
                notes.append("local LLM")
                if key:
                    _remember(key, fields, "local LLM")
            caption = fields["expanded_caption"].strip()
            ratio = fields.get("aspect_ratio")
            if aspect_ratio != AUTO:
                if ratio != aspect_ratio:
                    notes.append("the LLM chose %s; used your %s" % (ratio, aspect_ratio))
                ratio = aspect_ratio
            elif ratio not in RATIOS:
                notes.append("- the LLM chose no valid ratio (%r), so the canvas is 1:1" % ratio)
                ratio = "1:1"
        w, h = canvas(ratio, megapixels)
        hw, hh = scaled(w, h, hires_scale)
        lines = ["%s, draft %dx%d (%.1f MP), hi-res %dx%d (%.1f MP), caption %d words"
                 % (ratio, w, h, w * h / 1e6, hw, hh, hw * hh / 1e6, len(caption.split()))] + notes
        warnings = lint(caption)
        if hw * hh / 1e6 > MAX_MP + 0.5:
            warnings.append("the hi-res pass is %.1f MP, past the 20 MP H3-Image was made for; lower hires_scale"
                            % (hw * hh / 1e6))
        if w * h / 1e6 > NATIVE_MP + 0.5 and hires_scale > 1.0:
            warnings.append("the draft is already past H3-Image's native 16 MP; set hires_scale to 1 or lower "
                            "megapixels")
        report = "\n".join(lines + ["- " + x for x in warnings])
        return io.NodeOutput(caption, w, h, hw, hh, report, ui=ui.PreviewText(report))

    @staticmethod
    def _claude(request, aspect_ratio, model, effort):
        from . import llm_claude
        schema = SCHEMA if aspect_ratio == AUTO else dict(
            SCHEMA, properties=dict(SCHEMA["properties"], aspect_ratio={"type": "string", "enum": [aspect_ratio]}))
        try:
            return llm_claude.write_ir(*request, [], model, effort, schema=schema)
        except llm_claude.ClaudeError as e:
            raise RuntimeError("H3-Image Prompt: %s" % e) from e

    @staticmethod
    def _local(llm, idea, aspect_ratio, seed, temperature, max_tokens):
        from comfy_extras.nodes_textgen import TextGenerateV2
        # MiniMax's sampling for its expander (prompt/t2i/request_params.json)
        sampling = ({"sampling_mode": "on", "temperature": temperature, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                     "repetition_penalty": 1.0, "presence_penalty": 0.0, "seed": seed}
                    if temperature > 0 else {"sampling_mode": "off"})
        out = TextGenerateV2.execute(
            clip=llm, prompt=user_message(guides.load_image_pe("task"), idea, aspect_ratio), max_length=max_tokens,
            sampling_mode=sampling, thinking=False, use_default_template=True,
            system_prompt=guides.load_image_pe("system"))
        return parse_reply(out.args[0])


NODES = [H3ProImagePrompt]
