"""Viggle Remake through a long shot: chunked sampling with a raw-latent hold at every join.

Viggle Remake (https://huggingface.co/Viggle/Viggle-Remake) re-renders a source clip on MiniMax H3 fl2va: the clip
supplies motion, camera and framing, up to four pictures (usually a frame of the clip painted in an image editor)
supply the new look, and the source soundtrack is held clean. Its swap and edit LoRAs load with the stock Load LoRA
(Bypass, Model Only). One render is at most 345 frames, and 16 GB cards manage about 124 at 480p, so this node splits
a longer shot into overlapping windows. Each window holds one whole 17-frame cycle of the previous window's RAW
latent at its head (noise mask 0, never redrawn), taken from before that window's degraded tail, and is accepted
from right after the hold. Remake's own Prefix node re-encodes decoded frames instead, which shifts brightness and
drops the motion state at the join.

The conditioning, the keyframe release and the noise order are ported from Viggle's ComfyUI-Viggle-Remake nodes
(comfyui/ComfyUI-Viggle-Remake/nodes.py in that repository; Copyright Viggle; licensed under the Apache License 2.0,
see licenses/Apache-2.0.txt), so that pack doesn't have to be installed. Changes from it: the source is cut into
windows; a pin conditions only the windows that contain its frame; the canvas keeps the source's aspect ratio
instead of cropping to 16:9; the held latent goes in raw instead of re-encoded.
"""

import collections
import hashlib
import logging
import re
import time
import weakref

import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.patcher_extension
import comfy.sample
import comfy.samplers
import comfy.utils
import node_helpers
from comfy_api.latest import io, ui

from . import progress, ref_ir, refgen
from .encode import FPS_TOOLTIP, check_fps
from .race import clock

CATEGORY = "MiniMax H3 Pro"
FPS, AUDIO_SR, AUDIO_LATENT_FPS = 24, 32000, 40
MIN_FRAMES, MAX_FRAMES = 90, 345
# each Viggle Remake LoRA's 6-step schedule, and the summary tag its prompts start with
SCHEDULES = {"swap": (1.0, 0.990476, 0.965243, 0.923077, 0.8, 0.631579, 0.0),
             "edit": (1.0, 0.983607, 0.96, 0.923077, 0.857143, 0.705882, 0.0)}
TASK_TAGS = {"swap": "[video editing + character replacement]", "edit": "[video editing]"}
CACHE_SIZE = 48
_CACHE = collections.OrderedDict()
_LORA_RE = re.compile(r"viggle_remake_(swap|edit)", re.IGNORECASE)
_WINDOW_SEED_RE = re.compile(r"(\d+)\s*:\s*(\d+)")
_EULER = None


def frames_to_latents(fc):
    """Video latent frames for a 17n+5-frame clip: 5n+2."""
    return 2 if fc <= 5 else ((fc - 5) // 17) * 5 + 2


def frame_at_latent(k):
    """First pixel frame of video latent k (latents cover 1, 4, 4, 4, 4 frames per 17-frame cycle)."""
    return 17 * (k // 5) + (0, 1, 5, 9, 13)[k % 5]


def plan_windows(total, chunk, overlap, hold):
    """The (start frame, length) of each window and the padded length they cover.

    Windows start on the 17-frame grid and step by chunk - overlap. A last window that would run past the end starts
    as late as the grid allows (overlapping its neighbor more), and the source is padded by at most 16 frames.
    """
    if (chunk - 5) % 17 or not MIN_FRAMES <= chunk <= MAX_FRAMES:
        raise ValueError("chunk_frames must be 17n+5 between %d and %d, got %d" % (MIN_FRAMES, MAX_FRAMES, chunk))
    if hold % 17 or hold < 17:
        raise ValueError("hold_frames must be a multiple of 17, got %d" % hold)
    if total <= chunk:
        n = max(MIN_FRAMES, total + (5 - total) % 17)
        return [(0, n)], n
    step = chunk - overlap
    if step <= 0 or step % 17:
        raise ValueError("chunk_frames - overlap_frames must be a positive multiple of 17 (e.g. 124 and 39), got "
                         "%d - %d" % (chunk, overlap))
    if frames_to_latents(chunk) - step // 17 * 5 < hold // 17 * 5:
        raise ValueError("a %d-frame hold needs more overlap than %d frames; raise overlap_frames by 17 (39 suits "
                         "hold_frames 17) or lower hold_frames" % (hold, overlap))
    starts = [0]
    while starts[-1] + chunk < total:
        nxt = starts[-1] + step
        if nxt + chunk > total:
            nxt = max(starts[-1] + 17, -(-(total - chunk) // 17) * 17)
        starts.append(nxt)
    return [(s, chunk) for s in starts], starts[-1] + chunk


def bounce_index(m, n):
    """Indices that play m frames forward, then backward, and so on, for n frames (to pad a short source)."""
    if m <= 1:
        return [0] * n
    period = 2 * (m - 1)
    return [j if j < m else period - j for j in (i % period for i in range(n))]


def split_prompts(prompt, n):
    """One prompt for every window, or one per window separated by lines holding only ---."""
    parts = [p.strip() for p in re.split(r"(?m)^[ \t]*---[ \t]*\r?$", prompt)]
    parts = [p for p in parts if p]
    if not parts:
        raise ValueError("the prompt is empty")
    if len(parts) == 1:
        return parts * n
    if len(parts) != n:
        raise ValueError("the prompt has %d parts separated by --- lines, but the shot renders in %d windows; give "
                         "one prompt for all of them, or one per window (window_map lists them)" % (len(parts), n))
    return parts


def parse_pins(pins, n_refs, total):
    try:
        p = [int(x) for x in pins.replace(",", " ").split()]
    except ValueError:
        raise ValueError("pins takes whole frame numbers separated by commas or spaces, e.g. '72, 230', not %r" % pins) \
            from None
    if len(p) not in (0, n_refs):
        raise ValueError("give one pin per reference picture or none: %d pins, %d pictures" % (len(p), n_refs))
    bad = [x for x in p if not 0 <= x < total]
    if bad:
        raise ValueError("pins must be frames of the shot, 0 to %d; got %s" % (total - 1, bad))
    return p


def parse_window_seeds(text):
    """{window, counted from 1: seed} from pairs like '2:900, 3:901'. A lone 0 is none: a workflow saved when this was
    the number input rerender_window loads its 0 here."""
    text = str(text).strip()
    if text in ("", "0"):
        return {}
    pairs = [(int(w), int(s)) for w, s in _WINDOW_SEED_RE.findall(text)]
    if _WINDOW_SEED_RE.sub("", text).strip(" ,;\r\n\t") or any(w < 1 for w, _ in pairs):
        raise ValueError("window_seeds takes a window, a colon and its seed, e.g. '2:900' or '2:900, 3:901', counting "
                         "windows from 1; got %r" % text)
    seeds = dict(pairs)
    if len(seeds) < len(pairs):
        raise ValueError("window_seeds gives a window two seeds: %r" % text)
    return seeds


def window_pins(pins, start, length, free_from):
    """(picture index, frame within the window) for each pin in the window's redrawn part."""
    return [(j, p - start) for j, p in enumerate(pins) if start + free_from <= p < start + length]


def stamps(nf):
    # the conditioner's 2 fps block labels for an nf-frame clip: every 12th frame, merged in pairs, each pair
    # labeled with its mean time ("%.1f" rounds half to even, so the first block is <0.2 seconds>)
    idx, cursor = [], 0.0
    while round(cursor) < nf:
        if not idx or round(cursor) > idx[-1]:
            idx.append(round(cursor))
        cursor += FPS / 2
    t = [i / 2 for i in range(len(idx))]
    t += t[-1:] * (len(t) % 2)
    return [(t[i] + t[i + 1]) / 2 for i in range(0, len(t), 2)]


def canvas(w, h, short_edge):
    """The render size: short edge at short_edge, long edge rounded to a multiple of 32."""
    s = short_edge / min(w, h)
    long = max(32, round(max(w, h) * s / 32) * 32)
    return (long, short_edge) if w >= h else (short_edge, long)


def _resize(image, w, h, method="lanczos"):
    if (image.shape[1], image.shape[2]) == (h, w):
        return image
    return comfy.utils.common_upscale(image.movedim(-1, 1), w, h, method, "center").movedim(1, -1)


def _stretch(image, w, h):
    if (image.shape[1], image.shape[2]) == (h, w):
        return image
    return comfy.utils.common_upscale(image.movedim(-1, 1), w, h, "lanczos", "disabled").movedim(1, -1)


def prompt_task(prompt):
    """'swap' or 'edit' from the tag at the start of the prompt's summary, else None. A tag quoted elsewhere in the
    prompt doesn't count."""
    summary = ref_ir.parse_fields(prompt).get("summary", "").lstrip()
    return next((t for t, tag in TASK_TAGS.items() if summary.startswith(tag)), None)


def schedule_for(prompts):
    """The task whose schedule the prompts ask for, for a sampler without sigmas connected."""
    tasks = [prompt_task(p) for p in prompts]
    if None in tasks:
        raise ValueError("sigmas isn't connected, so the schedule follows the prompt, but %s summary doesn't start with "
                         "%s (swap) or %s (edit). Add the tag that fits, or connect Manual Sigmas"
                         % ("the prompt's" if not any(tasks) else "window %d's" % (tasks.index(None) + 1),
                            TASK_TAGS["swap"], TASK_TAGS["edit"]))
    if len(set(tasks)) > 1:
        raise ValueError("sigmas isn't connected, so the schedule follows the prompt, but some windows are written for "
                         "swap and others for edit. Use one task for the whole shot, or connect Manual Sigmas")
    return tasks[0]


def _written_for(wrong, n):
    """(who, whose summary) for a warning about the windows in `wrong`, of n."""
    if len(wrong) == n:  # one prompt repeated for every window, or every window's own
        return "the prompt is", "its summary starts"
    if len(wrong) == 1:
        return "window %d is" % wrong[0], "its summary starts"
    return "windows %s are" % ", ".join(map(str, wrong)), "their summaries start"


def schedule_warnings(prompts, sigmas):
    """The task each window's prompt was written for (its summary tag) against the schedule given: swap's sigmas under
    an edit prompt, or the other way round, means the LoRA, the schedule and the prompt don't all match."""
    got = [float(s) for s in sigmas.flatten()]
    given = next((t for t, sched in SCHEDULES.items()
                  if len(got) == len(sched) and all(abs(a - b) < 1e-4 for a, b in zip(got, sched))), None)
    if given is None:
        return []

    wrong = [i + 1 for i, p in enumerate(prompts) if prompt_task(p) not in (None, given)]
    if not wrong:
        return []
    want = "edit" if given == "swap" else "swap"
    who, summary = _written_for(wrong, len(prompts))
    return ["%s written for %s (%s %s), but sigmas is %s's schedule; disconnect sigmas to use the one that fits"
            % (who, want, summary, TASK_TAGS[want], given)]


def remake_lora(hidden):
    """'swap' or 'edit': the Viggle Remake LoRA on the model wire of the queued graph, by its file name. None when it
    has another name, when both are loaded, or when the graph isn't known."""
    graph = getattr(hidden, "prompt", None) or {}
    todo = [graph.get(str(getattr(hidden, "unique_id", "")), {}).get("inputs", {}).get("model")]
    seen, found = set(), set()
    while todo:
        value = todo.pop()
        if isinstance(value, str):
            found.update(m.lower() for m in _LORA_RE.findall(value))
        elif isinstance(value, list) and len(value) == 2 and str(value[0]) not in seen:  # a link: [node id, output]
            seen.add(str(value[0]))
            todo += graph.get(str(value[0]), {}).get("inputs", {}).values()
    return found.pop() if len(found) == 1 else None


def lora_warnings(prompts, lora):
    """The task each window's prompt was written for against the Remake LoRA that is loaded."""
    wrong = [i + 1 for i, p in enumerate(prompts) if lora and prompt_task(p) not in (None, lora)]
    if not wrong:
        return []
    want = "edit" if lora == "swap" else "swap"
    who, summary = _written_for(wrong, len(prompts))
    return ["%s written for %s (%s %s), but the %s LoRA is loaded; pick viggle_remake_%s_comfyui.safetensors in Load LoRA"
            % (who, want, summary, TASK_TAGS[want], lora, want)]


def euler():
    """The sampler for a node without one connected: always the same object, because the window cache keys on it."""
    global _EULER
    if _EULER is None:
        _EULER = comfy.samplers.sampler_object("euler")
    return _EULER


def time_left(seconds):
    minutes = round(seconds / 60)
    return "about %d min left" % minutes if minutes else "less than a minute left"


def pin_aspect_warnings(refs, pins, src_w, src_h):
    """A pinned picture becomes a keyframe on the shot's canvas: Picture 1 is stretched to it, the others cover-cropped.
    Either way a picture of another shape won't line up with the frame it's pinned to."""
    out = []
    for j, frame in enumerate(pins):
        rh, rw = refs[j].shape[1], refs[j].shape[2]
        if abs((rw / rh) / (src_w / src_h) - 1) > 0.02:
            out.append("Picture %d is %dx%d, another shape than the %dx%d shot, so as a pinned keyframe it is %s and "
                       "won't line up with frame %d; repaint the frame at the shot's aspect ratio (Scale Image to "
                       "Total Pixels, not a crop)" % (j + 1, rw, rh, src_w, src_h,
                                                      "stretched" if j == 0 else "cropped", frame))
    return out


def _release_keyframes(keyframe_until):
    def release(executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
        p = minimax_payload or {}
        if p.get("keyframes") and float(timestep.flatten()[0]) / 1000 < keyframe_until:
            refs = p.get("refs") or []
            minimax_payload = dict(p, keyframes=None, layout=None,
                                   cond_video_latents=[r["latent"] for r in refs if "latent" in r],
                                   cond_audio_latents=[r["audio_latent"] for r in refs
                                                       if r.get("audio_latent") is not None])
        return executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)
    return release


class _Noise:
    # one CPU generator, drawn once per reference and keyframe latent before the target's noise (Remake's order)
    def __init__(self, seed, skip):
        self.seed, self.skip = seed, skip

    def generate_noise(self, input_latent):
        g = torch.Generator().manual_seed(self.seed)
        for shape in self.skip:
            torch.randn(shape, generator=g)
        return comfy.nested_tensor.NestedTensor([torch.randn(t.shape, generator=g)
                                                 for t in input_latent["samples"].unbind()])


def _encode_audio(audio_vae, audio, start, nf):
    """The soundtrack for frames [start, start + nf) as clean target audio latents (silence without audio)."""
    import comfy.audio
    n = round((nf + 1) / FPS * AUDIO_SR)
    wav = torch.zeros(2, n)
    if audio is not None:
        wav, sr = audio["waveform"][0].float(), audio["sample_rate"]
        wav = wav.repeat(2, 1) if wav.shape[0] == 1 else wav[:2]
        wav = wav[:, round(start / FPS * sr):round((start + nf) / FPS * sr)]
        wav = comfy.audio.resample(wav, sr, AUDIO_SR) if sr != AUDIO_SR and wav.shape[1] else wav
    wav = torch.nn.functional.pad(wav, (0, max(0, n - wav.shape[1])))[:, :n]
    # zero-pad to whole 800-sample latent frames: VAE.encode would center-crop instead and shift the track
    wav = torch.nn.functional.pad(wav, (0, -n % 800))
    return audio_vae.encode(wav[None].movedim(1, -1))[..., :round(nf / FPS * AUDIO_LATENT_FPS)]


def _supports_dedup_h3_video_encode(vae):
    """True when `vae` encodes 17-frame blocks independently (`clip_length=17, token_drop=3`, no seamless tiling)."""
    fsm = getattr(vae, "first_stage_model", None)
    return (
        fsm is not None
        and getattr(fsm, "clip_length", None) == 17
        and getattr(fsm, "token_drop", None) == 3
        and hasattr(fsm, "encode_temporal")
        and not getattr(vae, "not_video", False)
        and not any(getattr(vae, "seamless_tiling", ()))
    )


def _encode_source_windows(vae, src, uncached):
    """VAE-encode `src[a:a + nf]` for each uncached window, deduplicating shared 17-frame cycles bit-exactly."""
    if len(uncached) < 2 or not _supports_dedup_h3_video_encode(vae):
        return {item["i"]: vae.encode(src[item["a"]:item["a"] + item["nf"]]) for item in uncached}

    needed_blks = sorted({
        blk
        for item in uncached
        for blk in range(item["a"] // 17, (item["a"] + item["nf"] - 5) // 17)
    })
    runs = []
    for blk in needed_blks:
        if runs and blk == runs[-1][1]:
            runs[-1] = (runs[-1][0], blk + 1)
        else:
            runs.append((blk, blk + 1))

    full_blk_z = {}
    tail_z = {}
    run_slices = {}
    for r_start, r_end in runs:
        z_run = vae.encode(src[r_start * 17:r_end * 17 + 5])
        run_slices[(r_start, r_end)] = z_run
        for blk in range(r_start, r_end):
            off = (blk - r_start) * 5
            full_blk_z[blk] = z_run[:, :, off:off + 5]
        tail_z[r_end * 17] = z_run[:, :, (r_end - r_start) * 5:]

    for item in uncached:
        tail_start = item["a"] + item["nf"] - 5
        if tail_start not in tail_z:
            tail_z[tail_start] = vae.encode(src[tail_start:tail_start + 5])

    z_by_window = {}
    for item in uncached:
        a, nf = item["a"], item["nf"]
        s_blk = a // 17
        e_blk = (a + nf - 5) // 17
        tail_start = a + nf - 5
        direct = None
        for (r_start, r_end), z_run in run_slices.items():
            if r_start <= s_blk and e_blk == r_end:
                direct = z_run[:, :, (s_blk - r_start) * 5:].contiguous()
                break
        if direct is not None:
            z_by_window[item["i"]] = direct
        else:
            parts = [full_blk_z[blk] for blk in range(s_blk, e_blk)]
            parts.append(tail_z[tail_start])
            z_by_window[item["i"]] = torch.cat(parts, dim=2)
    return z_by_window


def _encode_unique_prompts(clip, unique_keys, n_refs):
    """Encode unique `(prompt, nf)` entries in one CLIP residency pass (sharing prefix KV across prompts when possible)."""
    tokens_list = []
    for text_prompt, nf in unique_keys:
        segments = ["<Video 1>: ", *["<%.1f seconds>" % s for s in stamps(nf)],
                    *["<Picture %d>: " % (j + 1) for j in range(n_refs)], text_prompt]
        tokens = {"qwen3vl_32b": [[t for s in segments for t in clip.tokenize(s)["qwen3vl_32b"][0]]]}
        tokens_list.append(tokens)

    conds = None
    if len(tokens_list) >= 2:
        try:
            conds = refgen._encode_views_shared_prefix(clip, tokens_list)
        except Exception as e:
            logging.warning("MiniMax H3 Pro: Remake shared-prefix CLIP encoding fell back to sequential (%s)", e)
            conds = None
    if conds is None:
        conds = [clip.encode_from_tokens_scheduled(toks) for toks in tokens_list]
    return dict(zip(unique_keys, conds))


def fingerprint(t):
    """A digest of a tensor's shape and values: the frames and pictures upstream nodes hand over are new objects on
    every run even when nothing changed, so the cache keys on content."""
    t = t.detach().cpu().float().contiguous()
    h = hashlib.blake2b(repr(tuple(t.shape)).encode(), digest_size=16)
    if t.numel():  # memoryview can't cast an empty view
        h.update(memoryview(t.numpy()).cast("B"))
    return h.hexdigest()


def _cache_get(key, owners):
    hit = _CACHE.get(key)
    if hit is None:
        return None
    refs, value = hit
    if any(r() is not o for r, o in zip(refs, owners)):
        del _CACHE[key]
        return None
    _CACHE.move_to_end(key)
    return value


def _cache_put(key, owners, value):
    try:
        refs = [weakref.ref(o) for o in owners]
    except TypeError:
        return
    _CACHE[key] = (refs, value)
    while len(_CACHE) > CACHE_SIZE:
        _CACHE.popitem(last=False)


class RemakeHoldSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProRemakeHoldSampler",
            display_name="Remake Chunked Sampler, latent hold (H3 Pro)",
            category=CATEGORY,
            search_aliases=["minimax h3 pro", "viggle", "remake", "animate", "long video", "chunked", "windows",
                            "character swap", "video to video"],
            description="Re-renders a source clip with Viggle Remake through a shot of any length: overlapping windows "
                        "of chunk_frames, each starting from a held 17-frame cycle of the previous window's raw "
                        "latent, so the joins don't jump. The pictures set the new look, pins place them as "
                        "keyframes, and the source soundtrack is kept.",
            hidden=[io.Hidden.unique_id, io.Hidden.extra_pnginfo, io.Hidden.prompt],
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 fl2va with a Viggle Remake LoRA (swap or edit) from Load "
                                                "LoRA (Bypass, Model Only). Fast Sampling may sit anywhere on this wire."),
                io.Clip.Input("clip", tooltip="The H3 Qwen3-VL text encoder (CLIPLoader, type minimax)."),
                io.Vae.Input("vae", tooltip="The H3 video VAE."),
                io.Vae.Input("audio_vae", tooltip="The H3 audio VAE."),
                io.Image.Input("source", tooltip="The source shot's frames at 24 fps: motion, camera, framing and "
                                                 "everything the prompt doesn't change."),
                io.String.Input("prompt", multiline=True,
                                tooltip="Remake's six-section prompt (subject_definitions to non_diegetic_music). Its "
                                        "timestamps count from each window's start, so give one prompt per window, "
                                        "separated by lines holding only ---, or one prompt without timestamps for "
                                        "all of them. window_map lists the windows."),
                io.Image.Input("ref_1", tooltip="<Picture 1>: usually a frame of the source painted in an image editor."),
                io.String.Input("pins", default="",
                                tooltip="Optional: the frame of the shot each picture shows, e.g. '72' or '72, 230'. "
                                        "The window containing that frame starts from the picture as a keyframe; "
                                        "other windows use it as a plain reference."),
                io.Int.Input("short_edge", default=480, min=480, max=736, step=32,
                             tooltip="The render's short edge; the long edge follows the source's aspect ratio. 480 "
                                     "suits 16 GB cards."),
                io.Int.Input("chunk_frames", default=124, min=MIN_FRAMES, max=MAX_FRAMES, step=17,
                             tooltip="Frames per window, 17n+5. A shot this long or shorter renders in one window; one a few "
                                     "frames longer needs a second full window, so trim it to render in one."),
                io.Int.Input("overlap_frames", default=39, min=22, max=328, step=17,
                             tooltip="Frames each window shares with the previous one: the hold plus the previous "
                                     "window's tail, which is replaced. 39 suits hold_frames 17."),
                io.Int.Input("hold_frames", default=17, min=17, max=68, step=17,
                             tooltip="Frames of the previous window held at the head of each window (whole 17-frame "
                                     "cycles)."),
                io.Float.Input("keyframe_until", default=0.9, min=0.0, max=1.0, step=0.01,
                               tooltip="Pinned pictures condition every step whose sigma is at least this; below it "
                                       "they act as plain references. 0.9 releases them for the last two of six steps."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff,
                             control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="The first window's seed; each later window adds 1. Keep it fixed so finished "
                                     "windows come from the cache, and re-roll single windows in window_seeds."),
                io.String.Input("window_seeds", default="", placeholder="e.g. 2:900, 3:901",
                                tooltip="Other seeds for single windows, counted from 1: 2:900 renders window 2 again with "
                                        "seed 900, and 2:900, 3:901 keeps that one while you re-roll window 3. Each window "
                                        "starts from the one before it, so the windows after a changed one render again."),
                io.Int.Input("windows_to_render", default=0, min=0, max=999,
                             tooltip="0 renders the whole shot. 1 renders only the first window, so you can check the look "
                                     "first; 2 the first two, and so on. Set it back to 0 for the rest: finished windows "
                                     "come from the cache."),
                io.Audio.Input("audio", optional=True, tooltip="The soundtrack to keep, usually the source's own. "
                                                               "Silence when not connected."),
                io.Image.Input("ref_2", optional=True, tooltip="<Picture 2>."),
                io.Image.Input("ref_3", optional=True, tooltip="<Picture 3>."),
                io.Image.Input("ref_4", optional=True, tooltip="<Picture 4>."),
                io.Float.Input("fps", optional=True, force_input=True, tooltip=FPS_TOOLTIP),
                io.Sampler.Input("sampler", optional=True, tooltip="Optional: euler when not connected."),
                io.Sigmas.Input("sigmas", optional=True,
                                tooltip="Optional: when not connected, the 6-step schedule of the LoRA that the prompt is "
                                        "written for (swap or edit), read from the tag at the start of its summary."),
            ],
            outputs=[io.Image.Output(display_name="frames", tooltip="The re-rendered shot, or the windows rendered so far."),
                     io.Audio.Output(display_name="audio", tooltip="The kept soundtrack, cut to the shot."),
                     io.String.Output(display_name="window_map",
                                      tooltip="The windows, their frames, seeds and pins; also shown on the node.")],
        )

    @classmethod
    def validate_inputs(cls, window_seeds):
        """Called when Run is pressed, because this node often waits minutes for a repaint and the prompts. A connected
        input is None here. ComfyUI lists the error once for every input named, so this names only the one it checks."""
        try:
            parse_window_seeds(window_seeds or "")
        except ValueError as e:
            return str(e)
        return True

    @classmethod
    def execute(cls, model, clip, vae, audio_vae, source, prompt, ref_1, pins, short_edge, chunk_frames,
                overlap_frames, hold_frames, keyframe_until, sampler=None, sigmas=None, seed=0, window_seeds="",
                windows_to_render=0, audio=None, ref_2=None, ref_3=None, ref_4=None, fps=None) -> io.NodeOutput:
        # first, so a failure before the first real stage shows as one, not as the last run's report
        progress.say(cls, "starting")
        from comfy_extras.nodes_custom_sampler import Guider_Basic
        import latent_preview

        check_fps(fps)
        total = int(source.shape[0])
        windows, padded = plan_windows(total, int(chunk_frames), int(overlap_frames), int(hold_frames))
        prompts = split_prompts(prompt, len(windows))
        seeds = parse_window_seeds(window_seeds)
        count = min(int(windows_to_render) or len(windows), len(windows))
        end = sum(windows[count - 1])           # the last rendered window's end, which may be padding
        shown = min(end, total)
        schedule = ""
        if sigmas is None:
            task = schedule_for(prompts)
            sigmas, schedule = torch.tensor(SCHEDULES[task]), ", %s schedule" % task
        sampler = euler() if sampler is None else sampler
        refs_in = [r for r in (ref_1, ref_2, ref_3, ref_4) if r is not None]
        pin_list = parse_pins(pins, len(refs_in), total)
        hold = int(hold_frames) // 17 * 5
        dev = comfy.model_management.intermediate_device()
        w, h = canvas(source.shape[2], source.shape[1], int(short_edge))

        # known before any window renders, so they show under every stage, in time to stop the run, and in the report
        warnings = pin_aspect_warnings(refs_in, pin_list, source.shape[2], source.shape[1]) + \
            schedule_warnings(prompts, sigmas) + lora_warnings(prompts, remake_lora(getattr(cls, "hidden", None)))
        extra = sorted(k for k in seeds if k > len(windows))
        if extra:
            warnings.append("window_seeds has a seed for window %s, but this shot has %d window%s" % (
                ", ".join(map(str, extra)), len(windows), "" if len(windows) == 1 else "s"))
        for note in warnings:
            logging.warning("MiniMax H3 Pro, Remake Chunked Sampler: %s", note)

        def say(stage):
            progress.say(cls, "\n".join([stage, *("- " + note for note in warnings)]))

        # loaded models keep their identity while their loaders are unchanged; frames and pictures key by content
        owners = [model, clip, vae, audio_vae, sampler]
        content = [fingerprint(source), [fingerprint(r) for r in refs_in],
                   (fingerprint(audio["waveform"]), audio["sample_rate"]) if audio is not None else None]
        prev_key = hashlib.sha1(repr(("remake_hold_v2", [id(o) for o in owners], content, total, w, h, hold,
                                      float(keyframe_until), [float(s) for s in sigmas.flatten()])).encode()).digest()

        plan = []
        for i, (a, nf) in enumerate(windows[:count]):
            seed_i = seeds.get(i + 1, int(seed) + i) % (1 << 64)
            carry = 0 if i == 0 else hold
            lat0, latn = a // 17 * 5, frames_to_latents(nf)
            kf = window_pins(pin_list, a, nf, frame_at_latent(carry) if carry else 0)
            key = hashlib.sha1(prev_key + repr((i, a, nf, seed_i, prompts[i], kf)).encode()).digest()
            plan.append({
                "i": i, "a": a, "nf": nf, "seed_i": seed_i, "carry": carry,
                "lat0": lat0, "latn": latn, "kf": kf, "key": key,
                "cached": _cache_get(key, owners),
            })
            prev_key = key

        uncached = [item for item in plan if item["cached"] is None]
        ref_blocks, pin_latents = [], []
        z_by_window, za_by_window, text_cache = {}, {}, {}
        m = None

        if uncached:
            say("encoding the shot and the pictures (video VAE)")
            src = _resize(source[..., :3], w, h, "bicubic")
            if padded > total:
                src = src[bounce_index(total, padded)]
            refs = [r[:1, ..., :3] for r in refs_in]
            used_pins = {j for item in uncached for j, _ in item["kf"]}
            for j, r in enumerate(refs):
                rh, rw = r.shape[1], r.shape[2]
                th = max(32, round(rh * short_edge / min(rh, rw) / 32) * 32)
                tw = max(32, round(rw * short_edge / min(rh, rw) / 32) * 32)
                ref_blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16,
                                   "latent": vae.encode(_stretch(r, tw, th))})
                pin_latents.append(vae.encode(_stretch(r, w, h) if j == 0 else _resize(r, w, h)) if j in used_pins else None)
            z_by_window = _encode_source_windows(vae, src, uncached)
            del src

            say("encoding the soundtrack (audio VAE)")
            silent_cache = {}
            for item in uncached:
                nf = item["nf"]
                if audio is None and nf in silent_cache:
                    za_by_window[item["i"]] = silent_cache[nf]
                else:
                    za = _encode_audio(audio_vae, audio, item["a"], nf)
                    za_by_window[item["i"]] = za
                    if audio is None:
                        silent_cache[nf] = za

            unique_keys = list(dict.fromkeys((prompts[item["i"]], item["nf"]) for item in uncached))
            say("encoding the prompt%s (Qwen3-VL-32B)" % ("" if len(unique_keys) == 1 else "s"))
            text_cache = _encode_unique_prompts(clip, unique_keys, len(refs))

            m = model.clone()
            m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "h3pro_remake_keyframe_until",
                                   _release_keyframes(float(keyframe_until)))

        master_v = torch.zeros([1, 24, frames_to_latents(end), h // 16, w // 16], device=dev)
        part = count < len(windows)
        lines = ["%s%d window%s, %s%d frames (%.1fs) at %dx%d%s, %d-frame latent hold at each join:" % (
            "%d of " % count if part else "", len(windows), "" if len(windows) == 1 else "s",
            "%d of " % shown if part else "", total, shown / FPS, w, h, schedule, int(hold_frames))]
        pbar = comfy.utils.ProgressBar(count)
        todo, took = len(uncached), None
        for item in plan:
            i, a, nf = item["i"], item["a"], item["nf"]
            seed_i, carry = item["seed_i"], item["carry"]
            lat0, latn, kf, key = item["lat0"], item["latn"], item["kf"], item["key"]
            out_v = item["cached"]
            state = "cached"
            if out_v is None:
                # the last window's time, not the average: the first one's includes loading the model
                say("window %d of %d: rendering frames %d-%d%s" % (
                    i + 1, len(windows), a, min(a + nf, total) - 1, ", " + time_left(took * todo) if took else ""))
                z = z_by_window.pop(i)
                blocks = [{"kind": "video", "latent_t": z.shape[2], "latent_h": h // 16, "latent_w": w // 16,
                           "ref_audio_t": 0, "latent": z, "audio_latent": None}, *ref_blocks]
                keyframes = [{"resolved_frame_index": f, "latent": pin_latents[j]} for j, f in kf]
                values = {"minimax_refs": blocks}
                if keyframes:
                    values["minimax_keyframes"] = keyframes
                positive = node_helpers.conditioning_set_values(text_cache[(prompts[i], nf)], values)

                za = za_by_window.pop(i)
                # on the audio latent's device: the sampler concatenates the two before it moves them (--gpu-only)
                video = torch.zeros(1, 24, latn, h // 16, w // 16, device=za.device)
                vmask = torch.ones_like(video)
                if carry:
                    video[:, :, :carry] = master_v[:, :, lat0:lat0 + carry].to(video)
                    vmask[:, :, :carry] = 0
                samples = comfy.nested_tensor.NestedTensor((video, za))
                mask = comfy.nested_tensor.NestedTensor((vmask, torch.zeros_like(za)))
                samples = comfy.sample.fix_empty_latent_channels(m, samples)

                guider = Guider_Basic(m)
                guider.set_conds(positive)
                noise = _Noise(seed_i, [b["latent"].shape for b in blocks + keyframes])
                callback = latent_preview.prepare_callback(m, sigmas.shape[-1] - 1, {})
                started = time.monotonic()
                out = guider.sample(noise.generate_noise({"samples": samples}), samples, sampler, sigmas,
                                    denoise_mask=mask, callback=callback,
                                    disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed_i)
                out_v = out.unbind()[0].to(dev)
                _cache_put(key, owners, out_v)
                took, todo = time.monotonic() - started, todo - 1
                state = "rendered in " + clock(took)
            master_v[:, :, lat0 + carry:lat0 + latn] = out_v[:, :, carry:].to(master_v)
            b = min(a + nf, total) - 1
            held = "held %d-%d" % (a, frame_at_latent(carry) + a - 1) if carry else "no hold"
            pinned = ", pins %s" % ", ".join("Picture %d at %d" % (j + 1, f + a) for j, f in kf) if kf else ""
            lines.append("#%d: frames %d-%d, seed %d, %s, new from frame %d%s [%s]" % (
                i + 1, a, b, seed_i, held, a + frame_at_latent(carry), pinned, state))
            pbar.update(1)
        if part:
            lines.append("- the shot stops at frame %d; set windows_to_render to 0 for the rest" % (shown - 1))
        lines += ["- " + x for x in warnings]

        say("decoding the shot (video VAE)")
        frames = vae.decode(master_v)
        if frames.dim() == 5:
            frames = frames.reshape(-1, *frames.shape[-3:])
        frames = frames[:shown]
        if audio is not None:
            sr = audio["sample_rate"]
            out_audio = {"waveform": audio["waveform"][..., :round(shown / FPS * sr)], "sample_rate": sr}
        else:
            out_audio = {"waveform": torch.zeros(1, 2, round(shown / FPS * AUDIO_SR)), "sample_rate": AUDIO_SR}
        text = "\n".join(lines)
        return io.NodeOutput(frames, out_audio, text, ui=ui.PreviewText(text))


NODES = [RemakeHoldSampler]
