"""Viggle-Animate chunked sampling with a latent hold at every join (needs ComfyUI-Viggle-Animate-H3).

Viggle's own five_frame_anchor continues each window from the previous window's LAST five frames, decoded and
re-encoded into a fresh two-latent clip start, and only accepts positions that the previous window didn't cover. H3's
last frames come out degraded, the VAE round trip shifts brightness and drops the motion state, and an end-aligned
final window ends up used far past its anchor. All three show as jumps at the joins.

This sampler instead holds one whole 17-frame cycle of the previous output's RAW latent at the head of each window
(locked with a noise mask of 0, so it is not redrawn), taken from before the previous window's tail, and accepts the
new window from right after the hold, so its tail is replaced. The idea follows ComfyUI-H3-Motion-Context's masked
hold and Geiru drop (Roycho / seitanism / NikoDemon80).

Use Viggle-Animate Conditioning (H3, Windowed) with continuation = latent_overlap and overlap_frames = 39 (39 frames
of overlap = 12 latents: a 5-latent hold plus 7 dropped tail latents at chunk_frames 124).
"""

import hashlib
import sys

import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
from comfy_api.latest import io, ui

CATEGORY = "MiniMax H3 Pro"
FPS = 24


def _viggle():
    import nodes as comfy_nodes
    cls = comfy_nodes.NODE_CLASS_MAPPINGS.get("ViggleChunkedSampler")
    if cls is None:
        raise RuntimeError("Viggle Hold Sampler needs the ComfyUI-Viggle-Animate-H3 node pack")
    return sys.modules[cls.__module__], cls


def _frames_to_latents(fc):
    return 2 if fc <= 5 else ((fc - 5) // 17) * 5 + 2


def _frame_at_latent(k):
    return 17 * (k // 5) + (0, 1, 5, 9, 13)[k % 5]


class ViggleHoldSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProViggleHoldSampler",
            display_name="MiniMax H3 Pro: Viggle Chunked Sampler (latent hold)",
            category=CATEGORY,
            description="Drop-in for Viggle Chunked Sampler with seamless joins: each window starts from a held 17-frame "
                        "cycle of the previous output's raw latent (not its degraded last frames, not re-encoded), and "
                        "replaces the previous window's tail. Set the Windowed conditioning to latent_overlap with "
                        "overlap_frames 39.",
            inputs=[
                io.Guider.Input("guider"),
                io.Sampler.Input("sampler"),
                io.Sigmas.Input("sigmas"),
                io.Custom("VIGGLE_COND_SET").Input("cond_set"),
                io.Vae.Input("vae", tooltip="The H3 video VAE (final decode)."),
                io.Int.Input("seed", default=42, min=0, max=0xffffffffffffffff,
                             tooltip="Window i renders with seed + i."),
                io.Int.Input("hold_frames", default=17, min=17, max=68, step=17,
                             tooltip="Frames of the previous output held at the head of each window (whole 17-frame "
                                     "cycles)."),
                io.Int.Input("rerender_chunk", default=0, min=0, max=64,
                             tooltip="1-based window to re-roll with rerender_seed (0 = off). Later windows follow it."),
                io.Int.Input("rerender_seed", default=0, min=0, max=0xffffffffffffffff),
                io.Latent.Input("init", optional=True,
                                tooltip="Hi-res pass: start every window from this latent (a preview upscaled with "
                                        "MiniMax H3 Latent Upscale With Model to this conditioning's canvas) instead "
                                        "of noise. Use the last steps of the schedule as sigmas (e.g. 0.667, 0.429, 0) "
                                        "so only the detail is redrawn."),
                io.Custom("VIGGLE_COND_SET").Input("cond_set_late", optional=True,
                                                   tooltip="A second Windowed conditioning of the same clip and settings with "
                                                           "another reference still, used from window late_from_window on: "
                                                           "for a shot whose framing or visible body changes partway, e.g. "
                                                           "an arm that only rises into frame late in the shot."),
                io.Int.Input("late_from_window", default=0, min=0, max=64, optional=True,
                             tooltip="1-based window from which cond_set_late is used (0 = never). See the Chunk map."),
            ],
            outputs=[io.Image.Output(display_name="frames"), io.String.Output(display_name="chunk_map"),
                     io.Latent.Output(display_name="latent",
                                      tooltip="The whole shot's AV latent, e.g. to upscale for a hi-res pass.")],
        )

    @classmethod
    def execute(cls, guider, sampler, sigmas, cond_set, vae, seed, hold_frames, rerender_chunk,
                rerender_seed, init=None, cond_set_late=None, late_from_window=0) -> io.NodeOutput:
        vm, upstream = _viggle()
        base = upstream()
        vm._validate_sigmas(sigmas)
        windows, conds = cond_set["spans"], list(cond_set["conds"])
        late = cond_set_late is not None and int(late_from_window) > 0
        if late:
            if [tuple(w) for w in cond_set_late["spans"]] != [tuple(w) for w in windows] or                     tuple(cond_set_late["canvas"]) != tuple(cond_set["canvas"]):
                raise ValueError("cond_set_late must come from the same clip, canvas, chunk_frames and overlap_frames "
                                 "as cond_set")
            for i in range(int(late_from_window) - 1, len(conds)):
                conds[i] = cond_set_late["conds"][i]
        if cond_set.get("continuation") != "latent_overlap":
            raise ValueError("Set the Windowed conditioning's continuation to latent_overlap (overlap_frames 39); this "
                             "sampler does its own hold")
        hold = hold_frames // 17 * 5
        total_f = int(cond_set["total_frames"])
        ch, cw = cond_set["canvas"]
        total_lat = _frames_to_latents(total_f)
        total_a = round(total_f / FPS * 40)
        dev = comfy.model_management.intermediate_device()
        model = guider.model_patcher
        noise = vm.core_sampler.Noise_RandomNoise(int(seed))
        owners = (model, guider, sampler)
        sampling_key = base._sampling_key(noise, guider, sampler)

        master_v = torch.zeros([1, 24, total_lat, ch // 16, cw // 16], device=dev)
        master_a = torch.zeros([1, 32, 2, total_a], device=dev)
        init_v = init_a = None
        if init is not None:
            s_ = init["samples"]
            init_v, init_a = s_.tensors if getattr(s_, "is_nested", False) else (s_, None)
            if tuple(init_v.shape[2:]) != tuple(master_v.shape[2:]):
                raise ValueError("init is %s latent cells (t, h, w) but this conditioning's canvas is %s; upscale the "
                                 "preview to %dx%d" % (tuple(init_v.shape[2:]), tuple(master_v.shape[2:]), cw, ch))
            init_v = init_v.to(dev)
            init_a = init_a.to(dev) if init_a is not None and init_a.shape[-1] == total_a else None
        lines = ["%d windows, %d frames (%.1fs), %d-frame latent hold at each join:" % (len(windows), total_f,
                                                                                      total_f / FPS, hold_frames)]
        pbar = comfy.utils.ProgressBar(len(windows))
        prev_key = b"latent_hold_v1:%d" % hold
        filled_end = 0
        for i, (a, b, lat0, latn) in enumerate(windows):
            seed_i = (int(rerender_seed) if int(rerender_chunk) == i + 1 else int(seed) + i) % (1 << 64)
            carry = 0 if i == 0 else hold
            if i > 0:
                if lat0 % 5:
                    raise ValueError("window %d starts off the 17-frame grid" % (i + 1))
                if lat0 + carry > filled_end:
                    raise ValueError("windows overlap too little for a %d-frame hold: raise overlap_frames to 39 or "
                                     "more" % hold_frames)
            kp = prev_key
            # a refine depends on its own slice of the preview (and, via the chain, on earlier ones); kp is None when
            # the sampling can't be keyed (speed patches add model patches), and then nothing is cached
            if init_v is not None and kp is not None:
                kp += b":init:" + hashlib.sha1(init_v[:, :, lat0:lat0 + latn].float().cpu().numpy().tobytes()).digest()
            key = base._chunk_key(kp, sampling_key, conds[i], seed_i, ch, cw, (a, b, lat0, latn, carry), sigmas)
            cached = vm._chunk_cache_get(key, owners)
            if cached is None:
                if init_v is not None:
                    v = init_v[:, :, lat0:lat0 + latn].clone()
                else:
                    v = torch.zeros_like(master_v[:, :, lat0:lat0 + latn])
                if carry:
                    v[:, :, :carry] = master_v[:, :, lat0:lat0 + carry]
                a0, a1 = min(round(a / FPS * 40), total_a), min(round((b + 1) / FPS * 40), total_a)
                au = init_a[..., a0:a1].clone() if init_a is not None else torch.zeros_like(master_a[..., a0:a1])
                out_v, out_a = base._sample_window(noise, guider, sampler, sigmas, conds[i], seed_i, ch, cw, a, b,
                                                   carry, v, au)
                vm._chunk_cache_put(key, owners, out_v, out_a)
                state = "rendered"
            else:
                out_v, out_a = cached
                state = "cached"
            accept = lat0 + carry
            master_v[:, :, accept:lat0 + latn] = out_v[:, :, carry:].to(dev)
            filled_end = lat0 + latn
            prev_key = key
            lines.append("#%d: frames %d-%d, seed %d, held %d-%d, new from frame %d [%s]" % (
                i + 1, a, b, seed_i, a if carry else -1, _frame_at_latent(lat0 + carry) - 1 if carry else -1,
                _frame_at_latent(accept), state) + (", late reference" if late and i + 1 >= int(late_from_window) else ""))
            pbar.update(1)

        frames = vae.decode(master_v)
        if frames.dim() == 5:
            frames = frames.reshape(-1, *frames.shape[-3:])
        frames = frames[:int(cond_set.get("source_frames", frames.shape[0]))]
        text = "\n".join(lines)
        latent = {"samples": comfy.nested_tensor.NestedTensor((master_v, master_a))}
        return io.NodeOutput(frames, text, latent, ui=ui.PreviewText(text))


NODES = [ViggleHoldSampler]
