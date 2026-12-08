"""MiniMax H3 Pro nodes, built on ComfyUI's native H3 support (comfy_extras.nodes_minimax_h3). Each node leaves
the model-facing work to the stock implementation and adds only what it lacks.
"""

import math

import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.samplers
import comfy.utils
import folder_paths
import node_helpers
import nodes
from comfy_api.latest import ComfyExtension, io, ui
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, align_frame_count

from . import context_ir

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


def fit_image(image, width, height, fit):
    samples = image[:1, ..., :3].movedim(-1, 1)
    crop = "center" if fit == FITS[0] else "disabled"
    return comfy.utils.common_upscale(samples, width, height, "lanczos", crop).movedim(1, -1).clamp(0.0, 1.0)


class H3ProCanvas(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProCanvas",
            display_name="MiniMax H3 Pro: Canvas & Timing",
            category=CATEGORY,
            description="Picks the H3 canvas from the first frame's aspect ratio (768 short edge, the only size MiniMax trained "
                        "recipes for), crops the keyframes to it instead of stretching, and snaps the duration to the model's "
                        "17k+5 frame grid at 24 fps.",
            inputs=[
                io.Image.Input("first_frame", optional=True),
                io.Image.Input("last_frame", optional=True),
                io.Combo.Input("resolution", options=list(RESOLUTIONS), default="768p (native, best)",
                               tooltip="Short edge of the canvas. 768p is H3's native size; smaller is faster but softer."),
                io.Float.Input("seconds", default=5.0, min=0.5, max=15.1, step=0.01,
                               tooltip="Target duration. Snapped up to the 17k+5 grid (5.0 -> 5.167s, 8.0 -> 8.000s exactly). "
                                       "H3 was trained on ~5-15 s; shorter clips lose motion quality."),
                io.Combo.Input("fit", options=FITS, default=FITS[0],
                               tooltip="crop to fill: center-crop the keyframes to the canvas aspect (no distortion). "
                                       "stretch: the stock node's behavior, distorts when the aspect differs."),
                io.Combo.Input("aspect_without_image", options=list(ASPECTS), default="16:9", advanced=True,
                               tooltip="Canvas aspect when no keyframe is connected (text-to-video)."),
                io.Float.Input("hires_scale", default=1.5, min=1.0, max=2.5, step=0.05,
                               tooltip="Size of the optional hi-res pass relative to the canvas (768p x 1.5 = about 2K). The "
                                       "latent upscaler is trained at 2/2.25/2.5x and degrades below 1.5x; 1.5x avoided "
                                       "artifacts in dark skies that 2x showed in community tests."),
            ],
            outputs=[
                io.Image.Output(display_name="first_frame"),
                io.Image.Output(display_name="last_frame"),
                io.Int.Output(display_name="width"),
                io.Int.Output(display_name="height"),
                io.Int.Output(display_name="length"),
                io.Float.Output(display_name="seconds"),
                io.Int.Output(display_name="hires_width"),
                io.Int.Output(display_name="hires_height"),
                io.Image.Output(display_name="hires_first_frame"),
                io.Image.Output(display_name="hires_last_frame"),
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
        length = align_frame_count(max(5, round(seconds * FPS)))
        actual = length / FPS
        first = fit_image(first_frame, width, height, fit) if first_frame is not None else None
        last = fit_image(last_frame, width, height, fit) if last_frame is not None else None
        hires_w = max(GRID, round(width * hires_scale / GRID) * GRID)
        hires_h = max(GRID, round(height * hires_scale / GRID) * GRID)
        # fitted from the source image, so the hi-res keyframes keep the detail that the canvas-sized copy lost
        hires_first = fit_image(first_frame, hires_w, hires_h, fit) if first_frame is not None else None
        hires_last = fit_image(last_frame, hires_w, hires_h, fit) if last_frame is not None else None
        info = "%dx%d, %d frames = %.3f s; hi-res pass %dx%d" % (width, height, length, actual, hires_w, hires_h)
        if length < 107:
            info += "\nunder ~4.5 s is below H3's trained range"
        if anchor is not None:
            src = anchor.shape[2] / anchor.shape[1]
            if abs(src - width / height) > 0.02:
                info += "\nsource aspect %.3f vs canvas %.3f: %s" % (src, width / height, "cropped" if fit == FITS[0] else "STRETCHED")
        return io.NodeOutput(first, last, width, height, length, actual, hires_w, hires_h, hires_first, hires_last,
                             ui=ui.PreviewText(info))


PROVIDERS = ["claude", "local LLM (llm input)"]
NO_LLM = ("provider is local but nothing is connected to llm. If the loader is bypassed (purple), select it and press "
          "Ctrl+B.")


class H3ProContextIR(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from . import llm_claude
        return io.Schema(
            node_id="MiniMaxH3ProContextIR",
            display_name="MiniMax H3 Pro: Context-IR Prompt",
            category=CATEGORY,
            description="Produces the structured prompt H3 was trained on (alignment line + integrated_multimodal_description / "
                        "overall_soundscape / non_diegetic_music). Claude or a local vision LLM rewrites your idea while "
                        "looking at the keyframes, like MiniMax's closed H3-Context-IR. Code assembles the result, enforces "
                        "the sound setting and lints it.",
            inputs=[
                io.String.Input("idea", multiline=True, default="",
                                tooltip="What happens, in your own words. A finished Context-IR prompt (one that already has "
                                        "the fields) is never rewritten, only given the correct alignment line and sound setting."),
                io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=GRID, force_input=True),
                io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=GRID, force_input=True),
                io.Int.Input("length", default=124, min=5, max=3600, force_input=True),
                io.Image.Input("first_frame", optional=True),
                io.Image.Input("last_frame", optional=True),
                io.Autogrow.Input("character_refs", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Image.Input("ref", tooltip="Character identity reference (a character sheet, a face "
                                                        "close-up). Connected refs switch the prompt to ref2va format; "
                                                        "connect the same refs, in the same order, to Image + References "
                                                        "to Video. They become <Picture 2>, <Picture 3>..."),
                    prefix="ref_", min=0, max=8)),
                io.String.Input("reference_notes", multiline=True, default="",
                                tooltip="Optional: who is who in the references, e.g. 'Picture 2 and 3: Maya'."),
                io.Combo.Input("prompt_format", options=["auto", "ref2va"], default="auto",
                               tooltip="auto: the ref2va format when character refs are connected, otherwise image-to-video "
                                       "(fl2va). ref2va: always the ref2va format, also with no refs (for workflows "
                                       "running the ref2va model)."),
                io.Combo.Input("provider", options=PROVIDERS, default=PROVIDERS[0],
                               tooltip="claude: Anthropic API (anthropic_api_key.txt in the ComfyUI user folder, "
                                       "ANTHROPIC_API_KEY, the key saved in Windows' environment settings, or `ant auth "
                                       "login`), "
                                       "with MiniMax's full prompt guide as reference (downloaded on first use). "
                                       "local: the vision LLM connected to llm (only loaded when this is selected)."),
                io.Clip.Input("llm", optional=True, lazy=True,
                              tooltip="A vision-language model from CLIPLoader that works with Generate Text, e.g. qwen3vl_8b "
                                      "(type: stable_diffusion). Only loaded when provider is local."),
                io.Combo.Input("claude_model", options=llm_claude.MODELS, default=llm_claude.MODELS[0]),
                io.Combo.Input("claude_effort", options=llm_claude.EFFORTS, default="high",
                               tooltip="How hard Claude thinks before writing. high is a good default for one prompt; "
                                       "a prompt costs a few cents on Opus 5.5."),
                io.Combo.Input("sound", options=list(context_ir.SOUND_MODES), default="effects & ambience, no music",
                               tooltip="Enforced in code: when music is off, non_diegetic_music is always N/A and any music "
                                       "mention elsewhere is flagged in the report."),
                io.String.Input("music", default="", tooltip="Optional music direction, used only when sound includes music."),
                io.Combo.Input("camera", options=context_ir.CAMERA_MODES, default="auto",
                               tooltip="auto lets the LLM choose. Otherwise it writes this move with amplitude and speed."),
                io.Combo.Input("motion", options=list(context_ir.MOTION_MODES), default="auto",
                               tooltip="How much the subjects move. auto follows the idea."),
                io.String.Input("dialogue", multiline=True, default="",
                                tooltip="Spoken lines, one per row, used word for word. Optional speaker and language: "
                                        "\"girl: Look, it's melting!\", \"[French] De tout mon amour.\" Empty: nobody speaks."),
                io.Boolean.Input("enhance", default=True, tooltip="Rewrite the idea with the LLM. Off: format and lint only."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True,
                             tooltip="Change it for a different take (Claude has no seed; a new value still asks again)."),
                io.Float.Input("temperature", default=0.6, min=0.0, max=2.0, step=0.01, advanced=True,
                               tooltip="Local LLM only; 0 is greedy decoding."),
                io.Int.Input("max_tokens", default=1400, min=256, max=8192, advanced=True, tooltip="Local LLM only."),
            ],
            outputs=[io.String.Output(display_name="prompt"), io.String.Output(display_name="report")],
        )

    @classmethod
    def check_lazy_status(cls, provider=PROVIDERS[0], enhance=True, idea="", llm=None, **kwargs):
        finished = "integrated_multimodal_description:" in (idea or "") or "subject_definitions:" in (idea or "")
        wants_local = provider != PROVIDERS[0] and enhance and not finished
        return ["llm"] if wants_local and llm is None else []

    @classmethod
    def execute(cls, idea, width, height, length, provider, claude_model, claude_effort, sound, music, camera, motion,
                dialogue, enhance, seed, temperature=0.6, max_tokens=1400, first_frame=None, last_frame=None,
                llm=None, character_refs=None, reference_notes="", prompt_format="auto") -> io.NodeOutput:
        refs = _ordered_refs(character_refs)
        if refs or prompt_format == "ref2va":
            return cls._execute_ref(idea, width, height, length, provider, claude_model, claude_effort, sound, music,
                                    camera, motion, dialogue, enhance, seed, temperature, max_tokens, first_frame, llm,
                                    refs, reference_notes)
        mode = context_ir.task_mode(first_frame is not None, last_frame is not None)
        seconds = length / FPS
        lines = context_ir.parse_dialogue(dialogue)
        notes = []
        if "integrated_multimodal_description:" in idea or not enhance:
            fields = context_ir.parse_fields(idea)
            notes.append("used your text as written" if enhance else "enhance is off: used your text as written")
        elif provider == PROVIDERS[0]:
            fields, usage = cls._claude(idea, mode, seconds, length, width, height, sound, music, camera, motion, lines,
                                        first_frame, last_frame, claude_model, claude_effort)
            notes.append(usage)
        else:
            if llm is None:
                raise ValueError(NO_LLM)
            text = cls._local(llm, idea, mode, seconds, length, width, height, sound, music, camera, motion, lines,
                              first_frame, last_frame, seed, temperature, max_tokens)
            fields = context_ir.parse_fields(text)
            if not fields.get("integrated_multimodal_description") or "overall_soundscape" not in fields:
                notes.append("the local LLM's output wasn't Context-IR; fell back to your text")
                fields = context_ir.parse_fields(idea)
            else:
                notes.append("local LLM")
        fields = context_ir.enforce_sound(fields, sound)
        prompt = context_ir.assemble(fields, mode, seconds)
        warnings = context_ir.lint(prompt, mode, seconds, sound, lines)
        report = "\n".join(["mode %s, %.3f s, sound: %s" % (mode, seconds, sound)] + notes + ["- " + w for w in warnings])
        return io.NodeOutput(prompt, report, ui=ui.PreviewText(report + "\n\n" + prompt))

    @classmethod
    def _execute_ref(cls, idea, width, height, length, provider, claude_model, claude_effort, sound, music, camera, motion,
                     dialogue, enhance, seed, temperature, max_tokens, first_frame, llm, refs, reference_notes):
        from . import ref_ir
        if first_frame is None:
            raise ValueError("character references need the first frame connected (it becomes <Picture 1>)")
        seconds = length / FPS
        lines = context_ir.parse_dialogue(dialogue)
        images = [("<Picture 1> (exact first frame):", first_frame[:1])] + \
                 [("<Picture %d> (identity reference):" % (i + 2), r[:1]) for i, r in enumerate(refs)]
        notes = []
        if "subject_definitions:" in idea or not enhance:
            fields = ref_ir.parse_fields(idea)
            notes.append("used your text as written" if enhance else "enhance is off: used your text as written")
        else:
            user = ref_ir.user_message(idea, seconds, length, width, height, len(refs), reference_notes, sound, music,
                                       camera, motion, lines)
            if provider == PROVIDERS[0]:
                from . import llm_claude
                try:
                    fields, usage = llm_claude.write_ir(ref_ir.system_prompt(True), user, images, claude_model,
                                                        claude_effort, schema=ref_ir.SCHEMA)
                except llm_claude.ClaudeError as e:
                    raise RuntimeError("Context-IR: %s" % e) from e
                notes.append(usage)
            else:
                if llm is None:
                    raise ValueError(NO_LLM)
                from comfy_extras.nodes_textgen import TextGenerateV2
                sampling = ({"sampling_mode": "on", "temperature": temperature, "top_k": 64, "top_p": 0.95, "min_p": 0.05,
                             "repetition_penalty": 1.05, "presence_penalty": 0.0, "seed": seed}
                            if temperature > 0 else {"sampling_mode": "off"})
                out = TextGenerateV2.execute(
                    clip=llm, prompt=user, max_length=max(max_tokens, 2000), sampling_mode=sampling, thinking=False,
                    use_default_template=True, system_prompt=ref_ir.system_prompt(False),
                    images={"image%d" % (i + 1): img for i, (_, img) in enumerate(images)})
                fields = ref_ir.parse_fields(out.args[0])
                notes.append("local LLM")
        fields = context_ir.enforce_sound(fields, sound)
        prompt = ref_ir.assemble(fields)
        warnings = ref_ir.lint(prompt, seconds, len(refs), sound, lines)
        report = "\n".join(["mode ref2va (first frame + %d reference%s), %.3f s, sound: %s"
                            % (len(refs), "" if len(refs) == 1 else "s", seconds, sound)]
                           + notes + ["- " + w for w in warnings])
        return io.NodeOutput(prompt, report, ui=ui.PreviewText(report + "\n\n" + prompt))

    @staticmethod
    def _images(mode, first_frame, last_frame):
        labels = {"i2va": ["<Picture 1> (first frame):"], "fl2va": ["Picture 1 (first frame):", "Picture 2 (last frame):"],
                  "l2va": ["<Picture 1> (last frame):"], "t2va": []}[mode]
        frames = [x[:1] for x in (first_frame, last_frame) if x is not None]
        return list(zip(labels, frames))

    @classmethod
    def _claude(cls, idea, mode, seconds, frames, width, height, sound, music, camera, motion, lines,
                first_frame, last_frame, model, effort):
        from . import llm_claude
        user = context_ir.user_message(idea, mode, seconds, frames, width, height, sound, music, camera, motion, lines,
                                       structured=True)
        try:
            return llm_claude.write_ir(context_ir.system_prompt(True), user,
                                       cls._images(mode, first_frame, last_frame), model, effort)
        except llm_claude.ClaudeError as e:
            raise RuntimeError("Context-IR: %s" % e) from e

    @classmethod
    def _local(cls, llm, idea, mode, seconds, frames, width, height, sound, music, camera, motion, lines,
               first_frame, last_frame, seed, temperature, max_tokens):
        from comfy_extras.nodes_textgen import TextGenerateV2

        images = {"image%d" % (i + 1): img for i, (_, img) in enumerate(cls._images(mode, first_frame, last_frame))}
        if temperature > 0:
            sampling = {"sampling_mode": "on", "temperature": temperature, "top_k": 64, "top_p": 0.95, "min_p": 0.05,
                        "repetition_penalty": 1.05, "presence_penalty": 0.0, "seed": seed}
        else:
            sampling = {"sampling_mode": "off"}
        out = TextGenerateV2.execute(
            clip=llm, prompt=context_ir.user_message(idea, mode, seconds, frames, width, height, sound, music, camera,
                                                     motion, lines, structured=False),
            max_length=max_tokens, sampling_mode=sampling, thinking=False, use_default_template=True,
            system_prompt=context_ir.system_prompt(False), images=images or None)
        return context_ir.strip_wrapping(out.args[0])


def _encode_audio(audio_vae, audio, audio_t):
    """AUDIO -> H3 audio latent [1, 32, 2, audio_t], resampled for the VAE, cut or zero-padded to the video's length."""
    import comfy.audio
    waveform, sr = audio["waveform"][:1], int(audio["sample_rate"])
    if waveform.shape[1] == 1:
        waveform = waveform.repeat(1, 2, 1)  # the H3 audio VAE is stereo
    vae_sr = int(getattr(audio_vae, "audio_sample_rate", 32000))
    if sr != vae_sr:
        waveform = comfy.audio.resample(waveform, sr, vae_sr)
    z = audio_vae.encode(waveform[:, :2].movedim(1, -1))
    if z.shape[-1] >= audio_t:
        return z[..., :audio_t]
    return torch.cat([z, z.new_zeros(z.shape[:-1] + (audio_t - z.shape[-1],))], dim=-1)


def _first_frame_latent(cond):
    for kf in cond[0][1].get("minimax_keyframes", []):
        if kf["resolved_frame_index"] == 0 and kf.get("latent") is not None:
            return kf["latent"]
    return None


def _with_masks(latent, video, audio, lock_z, freeze_audio):
    """Write the locked first frame into the video stream and build the nested denoise mask
    (0 = keep: frame 0 when locked, the whole audio stream when frozen)."""
    video = video.clone()
    vmask = torch.ones((1, 1) + tuple(video.shape[2:]), dtype=torch.float32, device=video.device)
    if lock_z is not None:
        video[:, :, :1] = lock_z[:, :, :1].to(video)
        vmask[:, :, 0] = 0.0
    amask = (torch.zeros_like if freeze_audio else torch.ones_like)(audio, dtype=torch.float32)
    out = dict(latent)
    out["samples"] = comfy.nested_tensor.NestedTensor((video, audio))
    out.pop("noise_mask", None)
    if lock_z is not None or freeze_audio:
        out["noise_mask"] = comfy.nested_tensor.NestedTensor((vmask, amask))
    return out


class H3ProImageToVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProImageToVideo",
            display_name="MiniMax H3 Pro: Image to Video",
            category=CATEGORY,
            description="The stock MiniMax H3 Image to Video conditioning, plus a latent-locked first frame, the first-frame "
                        "conditioning strength, and optional audio drive (your audio locked into the latent so the video is "
                        "generated to match it).",
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae"),
                io.String.Input("prompt", multiline=True, force_input=True),
                io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=GRID, force_input=True),
                io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=GRID, force_input=True),
                io.Int.Input("length", default=124, min=5, max=3600, force_input=True),
                io.Image.Input("first_frame", optional=True),
                io.Image.Input("last_frame", optional=True),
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
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output()],
        )

    @classmethod
    def execute(cls, clip, vae, prompt, width, height, length, lock_first_frame, first_frame_strength=0.999,
                first_frame=None, last_frame=None, drive_audio=None, audio_vae=None) -> io.NodeOutput:
        cond, latent = MiniMaxH3ImageToVideo.execute(clip, vae, prompt, width, height, length,
                                                     first_frame=first_frame, last_frame=last_frame).args
        if abs(first_frame_strength - 0.999) > 1e-6:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_visual_cond_noise_aug": first_frame_strength})
        video, audio = latent["samples"].tensors
        if drive_audio is not None:
            if audio_vae is None:
                raise ValueError("drive_audio needs the H3 audio VAE connected to audio_vae")
            audio = _encode_audio(audio_vae, drive_audio, audio.shape[-1]).to(audio)
        # the stock node already encoded the first frame as a one-frame causal latent, which is what the target's
        # first latent frame decodes to
        lock_z = _first_frame_latent(cond) if lock_first_frame and first_frame is not None else None
        return io.NodeOutput(cond, _with_masks(latent, video, audio, lock_z, drive_audio is not None))


class H3ProHiResPass(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProHiResPass",
            display_name="MiniMax H3 Pro: Hi-Res Pass",
            category=CATEGORY,
            description="Prepares the second (hi-res) pass from the upscaled pass-1 latent: re-encodes the keyframes at the "
                        "new size (H3 places keyframe rows on the target's spatial grid), re-locks the first frame, and "
                        "freezes pass 1's audio so only the picture is refined. The text conditioning is reused, so the "
                        "Qwen3-VL encoder doesn't run again.",
            inputs=[
                io.Conditioning.Input("positive", tooltip="Pass 1's conditioning."),
                io.Vae.Input("vae"),
                io.Latent.Input("samples", tooltip="The upscaled AV latent (MiniMax H3 Latent Upscale With Model)."),
                io.Image.Input("first_frame", optional=True, tooltip="The first frame fitted at the hi-res size."),
                io.Image.Input("last_frame", optional=True, tooltip="The last frame fitted at the hi-res size."),
                io.Boolean.Input("lock_first_frame", default=True),
                io.Boolean.Input("freeze_audio", default=True,
                                 tooltip="Keep pass 1's audio exactly; the hi-res pass only refines the picture."),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output()],
        )

    @classmethod
    def execute(cls, positive, vae, samples, lock_first_frame, freeze_audio, first_frame=None,
                last_frame=None) -> io.NodeOutput:
        s = samples["samples"]
        if not getattr(s, "is_nested", False):
            raise ValueError("Hi-Res Pass expects the joint MiniMax H3 AV latent")
        video, audio = s.tensors
        lat_t, lat_h, lat_w = video.shape[2:]
        last_index = sum((1, 4, 4, 4, 4)[k % 5] for k in range(lat_t)) - 1

        def encode(image):
            image = image[:1, ..., :3]
            if (image.shape[2], image.shape[1]) != (lat_w * 16, lat_h * 16):
                image = fit_image(image, lat_w * 16, lat_h * 16, FITS[0])
            return vae.encode(image)

        keyframes = []
        for kf in positive[0][1].get("minimax_keyframes", []):
            kf = dict(kf)
            if kf.get("latent") is not None:
                if kf["resolved_frame_index"] == 0 and first_frame is not None:
                    kf["latent"] = encode(first_frame)
                elif kf["resolved_frame_index"] == last_index and last_frame is not None:
                    kf["latent"] = encode(last_frame)
                elif tuple(kf["latent"].shape[-2:]) != (lat_h, lat_w):
                    raise ValueError("a keyframe at frame %d is %dx%d latent pixels but the hi-res pass is %dx%d; connect "
                                     "its hi-res image" % (kf["resolved_frame_index"], kf["latent"].shape[-1],
                                                            kf["latent"].shape[-2], lat_w, lat_h))
            keyframes.append(kf)
        if keyframes:
            positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})
        lock_z = _first_frame_latent(positive) if lock_first_frame and first_frame is not None else None
        return io.NodeOutput(positive, _with_masks(samples, video, audio, lock_z, freeze_audio))


class H3ProReferenceImageToVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProReferenceImageToVideo",
            display_name="MiniMax H3 Pro: Image + References to Video",
            category=CATEGORY,
            description="Character-consistent image-to-video for the ref2va checkpoint: the first frame is <Picture 1> "
                        "(exact start, also anchored as a frame-0 keyframe and latent-locked) and the character references "
                        "are <Picture 2>, <Picture 3>... (identity through cuts, close-ups and new angles). Use with a "
                        "Context-IR prompt that has the same references connected.",
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae"),
                io.String.Input("prompt", multiline=True, force_input=True),
                io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=GRID, force_input=True),
                io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=GRID, force_input=True),
                io.Int.Input("length", default=124, min=5, max=3600, force_input=True),
                io.Image.Input("first_frame"),
                io.Autogrow.Input("character_refs", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Image.Input("ref", tooltip="Character identity reference, in the same order as on the "
                                                        "Context-IR node."),
                    prefix="ref_", min=0, max=8)),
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
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output()],
        )

    @classmethod
    def execute(cls, clip, vae, prompt, width, height, length, first_frame, ref_image_size, anchor_first_frame,
                lock_first_frame, character_refs=None) -> io.NodeOutput:
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo
        refs = {"ref_image_0": first_frame[:1]}
        for i, r in enumerate(_ordered_refs(character_refs)):
            refs["ref_image_%d" % (i + 1)] = r[:1]
        cond, latent = MiniMaxH3ReferenceToVideo.execute(clip, prompt, width, height, length, ref_image_size=ref_image_size,
                                                         vae=vae, ref_images=refs).args
        video, audio = latent["samples"].tensors
        z = None
        if anchor_first_frame or lock_first_frame:
            image = first_frame[:1, ..., :3]
            if (image.shape[2], image.shape[1]) != (width, height):
                image = fit_image(image, width, height, FITS[0])
            z = vae.encode(image)
        if anchor_first_frame:
            keyframes = list(cond[0][1].get("minimax_keyframes", [])) + [{"resolved_frame_index": 0, "latent": z}]
            cond = node_helpers.conditioning_set_values(cond, {"minimax_keyframes": keyframes})
        return io.NodeOutput(cond, _with_masks(latent, video, audio, z if lock_first_frame else None, False))


def _ordered_refs(refs):
    """Autogrow dict {'ref_0': image, 'ref_3': image, ...} -> images in slot order, empty slots dropped."""
    if not refs:
        return []
    names = sorted((n for n in refs if refs[n] is not None), key=lambda n: int(n.rsplit("_", 1)[-1]))
    return [refs[n] for n in names]


PRESETS = {
    "Quality: base model, 30 steps": {"steps": 30, "sampler": "res_multistep", "shift": (12.0, 3.0), "lora": False},
    "Reference: base model, 50 steps Euler (MiniMax/SGLang default)": {"steps": 50, "sampler": "euler", "shift": (12.0, 3.0), "lora": False},
    "Draft: base model, 20 steps (stock template)": {"steps": 20, "sampler": "res_multistep", "shift": (12.0, 3.0), "lora": False},
    "Turbo LoRA 768p (4/8-step v1.x 768p, shift 6/3)": {"steps": 8, "sampler": "euler", "shift": (6.0, 3.0), "lora": True},
    "Turbo LoRA 544p (fl2v 8-step v1.0, shift 12/3)": {"steps": 8, "sampler": "euler", "shift": (12.0, 3.0), "lora": True},
    "Hi-res pass: Turbo LoRA 768p, 4 steps (use denoise ~0.3)": {"steps": 4, "sampler": "res_multistep", "shift": (12.0, 3.0), "lora": True},
}


class H3ProSamplingPreset(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProSamplingPreset",
            display_name="MiniMax H3 Pro: Sampling Preset",
            category=CATEGORY,
            description="Applies the flow shift (and Turbo LoRA) and builds the sampler and sigmas each H3 variant was "
                        "trained for. The released H3 weights are CFG-distilled: use BasicGuider, no negative prompt.",
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("preset", options=list(PRESETS), default=list(PRESETS)[0]),
                io.Combo.Input("turbo_lora", options=["none"] + folder_paths.get_filename_list("loras"), default="none",
                               tooltip="Used only by the Turbo presets. Match the LoRA to the preset: 768p LoRAs were trained "
                                       "at shift 6/3, the 544p fl2v 8-step v1.0 at 12/3."),
                io.Float.Input("lora_strength", default=1.0, min=0.0, max=2.0, step=0.01),
                io.Int.Input("steps", default=0, min=0, max=200, tooltip="0 uses the preset's step count."),
                io.Float.Input("denoise", default=1.0, min=0.01, max=1.0, step=0.01,
                               tooltip="Below 1: only the last `steps` steps of a longer schedule (like BasicScheduler), "
                                       "for refining an existing latent. The hi-res pass uses about 0.3."),
                io.Combo.Input("scheduler", options=comfy.samplers.SCHEDULER_NAMES, default="simple", advanced=True,
                               tooltip="simple + the flow shift reproduces the reference sigma schedule."),
            ],
            outputs=[io.Model.Output(), io.Sampler.Output(), io.Sigmas.Output()],
        )

    @classmethod
    def execute(cls, model, preset, turbo_lora, lora_strength, steps, denoise=1.0, scheduler="simple") -> io.NodeOutput:
        p = PRESETS[preset]
        if p["lora"]:
            if turbo_lora == "none":
                raise ValueError("The '%s' preset needs a Turbo LoRA selected in turbo_lora" % preset)
            if lora_strength > 0:
                model = nodes.LoraLoaderModelOnly().load_lora_model_only(model, turbo_lora, lora_strength)[0]
        model = MiniMaxH3SigmaShift.execute(model, *p["shift"]).args[0]
        n = steps or p["steps"]
        total = n if denoise >= 0.9999 else int(n / denoise)
        sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), scheduler, total).cpu()
        sigmas = sigmas[-(n + 1):]
        return io.NodeOutput(model, comfy.samplers.sampler_object(p["sampler"]), sigmas)


class MiniMaxH3ProExtension(ComfyExtension):
    async def get_node_list(self):
        from .refgen import NODES as REFGEN_NODES
        from .encode import NODES as ENCODE_NODES
        from .viggle_hold import NODES as HOLD_NODES
        return [H3ProCanvas, H3ProContextIR, H3ProImageToVideo, H3ProReferenceImageToVideo, H3ProHiResPass,
                H3ProSamplingPreset, *REFGEN_NODES, *ENCODE_NODES, *HOLD_NODES]


async def comfy_entrypoint() -> MiniMaxH3ProExtension:
    return MiniMaxH3ProExtension()
