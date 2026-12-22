import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
from comfy_api.latest import io, ui

CATEGORY = "MiniMax H3 Pro"
NO_AUDIO_VAE = "audio needs the H3 audio VAE connected to audio_vae"
_UNSET = object()  # an input that isn't connected


FPS_TOOLTIP = ("The source video's frame rate (Get Video Components). H3 works at 24 fps, so any other rate stops "
               "with an error instead of changing the video's speed.")


def is_24_fps(fps):
    """Whether H3 can take footage at this rate as it is, which includes 23.976 fps."""
    return abs(float(fps) - 24) <= 0.05


def check_fps(fps):
    """Stop on a source that isn't 24 fps, H3's rate, instead of silently changing its speed."""
    if fps is not None and not is_24_fps(fps):
        raise ValueError("this video is %.3f fps, but H3 works at 24 fps and would play it %.3fx as long; put Video to "
                         "24 fps right after Load Video" % (fps, fps / 24))


def _mask_to_latent_grid(mask, latent_t, lat_h, lat_w):
    """[N, H, W] strength per frame (N = 17k+5, or 1 for a static mask) -> [1, 1, latent_t, lat_h, lat_w]. H3 packs
    the first frame alone and then groups of 4, so each latent frame takes the max over the frames it covers, and each
    cell the max over its pixels.
    """
    n, h, w = mask.shape
    if n == 1:
        m = mask[:, None]
        if h % lat_h == 0 and w % lat_w == 0:
            m = F.max_pool2d(m, (h // lat_h, w // lat_w))[:, 0]
        else:
            m = F.adaptive_max_pool2d(m, (lat_h, lat_w))[:, 0]
        return m.clamp(0, 1).expand(latent_t, lat_h, lat_w)[None, None].contiguous()
    rows = []
    for k in range(latent_t):
        start = 17 * (k // 5) + (0, 1, 5, 9, 13)[k % 5]
        count = 1 if k % 5 == 0 else 4
        rows.append(mask[start:start + count].amax(0))
    m = torch.stack(rows)[:, None]
    if h % lat_h == 0 and w % lat_w == 0:
        m = F.max_pool2d(m, (h // lat_h, w // lat_w))[:, 0]
    else:
        m = F.adaptive_max_pool2d(m, (lat_h, lat_w))[:, 0]
    return m[None, None].clamp(0, 1)


class EncodeFramesAV(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProEncodeFrames",
            display_name="Frames to AV Latent (H3 Pro)",
            category=CATEGORY,
            search_aliases=["minimax h3 pro", "encode video", "refine video", "vae encode", "video to latent"],
            description="VAE-encodes frames into the joint H3 latent for refining existing video (sampled with denoise "
                        "< 1). The frames are taken as 24 fps, H3's rate. Any frame count works: it's padded up to H3's 17k+5 grid by repeating the last frame, and "
                        "the frame_count output gives the original count for trimming the decoded video (Image From Batch). "
                        "Optional per-region strength: H3 runs each 32 px patch at strength x sigma, so 0 keeps it "
                        "exactly, 1 refines it fully. Optional real audio, frozen, so the refine lip-syncs to the actual "
                        "soundtrack instead of an empty latent.",
            inputs=[io.Image.Input("frames", tooltip="The video's frames, at 24 fps (Get Video Components)."),
                    io.Vae.Input("vae", tooltip="The H3 video VAE."),
                    io.Mask.Input("strength", optional=True,
                                  tooltip="Per-frame refine strength (0-1) at the frames' size, e.g. a soft mask "
                                          "around a face. Without it everything is refined."),
                    io.Audio.Input("audio", optional=True, tooltip="The shot's soundtrack (frozen, not regenerated)."),
                    io.Vae.Input("audio_vae", optional=True, tooltip="The H3 audio VAE, needed for audio. Without audio, connect it "
                                                                "to freeze true silence instead of an empty latent."),
                    io.Float.Input("fps", optional=True, force_input=True, tooltip=FPS_TOOLTIP)],
            outputs=[io.Latent.Output(tooltip="The joint audio-video latent with its strength mask, for a refine."),
                     io.Int.Output(display_name="frame_count",
                                   tooltip="The input's frame count, before padding: trim the decoded video to it.")],
        )

    @classmethod
    def validate_inputs(cls, audio=_UNSET, audio_vae=_UNSET):
        """Called when Run is pressed. A connected input is None here, since nothing has run yet."""
        return NO_AUDIO_VAE if audio is None and audio_vae is _UNSET else True

    @classmethod
    def execute(cls, frames, vae, strength=None, audio=None, audio_vae=None, fps=None) -> io.NodeOutput:
        from comfy_extras.nodes_minimax_h3 import AUDIO_LATENT_FPS, video_latent_t
        from .nodes import _encode_audio
        check_fps(fps)
        if audio is not None and audio_vae is None:
            raise ValueError(NO_AUDIO_VAE)
        orig = frames.shape[0]
        n = max(5, orig + (5 - orig) % 17)
        if n > orig:
            frames = torch.cat([frames, frames[-1:].expand(n - orig, -1, -1, -1)], 0)
        z = vae.encode(frames[..., :3]).float()
        if z.shape[2] != video_latent_t(n):
            raise ValueError("unexpected latent length %d for %d frames; is this the H3 video VAE?" % (z.shape[2], n))
        audio_t = round(n / 24 * AUDIO_LATENT_FPS)
        if audio is not None:
            aud = _encode_audio(audio_vae, audio, audio_t).float().to(z.device)
        elif audio_vae is not None:  # a zero latent isn't silence: encode silence for the frozen track
            silence = {"waveform": torch.zeros(1, 2, 0), "sample_rate": int(getattr(audio_vae, "audio_sample_rate", 32000))}
            aud = _encode_audio(audio_vae, silence, audio_t).float().to(z.device)
        else:
            aud = z.new_zeros((1, 32, 2, audio_t))
        if strength is not None:
            sm = strength.float()
            sm = sm.reshape(-1, sm.shape[-2], sm.shape[-1])  # MASK may be [H, W] or [B, 1, H, W] too
            if sm.shape[0] == 1:
                vmask = _mask_to_latent_grid(sm, z.shape[2], z.shape[3], z.shape[4]).to(z.device)
            else:
                if sm.shape[0] < n:
                    sm = torch.cat([sm, sm[-1:].expand(n - sm.shape[0], -1, -1)], 0)
                vmask = _mask_to_latent_grid(sm[:n], z.shape[2], z.shape[3], z.shape[4]).to(z.device)
        else:
            vmask = torch.ones((1, 1) + tuple(z.shape[2:]), dtype=torch.float32, device=z.device)
        latent = {"samples": comfy.nested_tensor.NestedTensor((z, aud)),
                  "noise_mask": comfy.nested_tensor.NestedTensor((vmask, torch.zeros_like(aud)))}
        info = "%d frames" % orig if n == orig else "%d frames, padded to %d with the last frame" % (orig, n)
        if audio is not None:
            got, want = audio["waveform"].shape[-1] / float(audio["sample_rate"]), n / 24
            if abs(got - want) > 0.05:
                info += "\n- audio is %.2f s; %s to the video's %.2f s" % (
                    got, "padded with silence" if got < want else "cut", want)
        return io.NodeOutput(latent, orig, ui=ui.PreviewText(info))


class RegionHiRes(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProRegionHiRes",
            display_name="Region Hi-Res Latent (H3 Pro)",
            category=CATEGORY,
            search_aliases=["minimax h3 pro", "region", "inpaint", "masked refine"],
            description="Second pass of a region regeneration: puts the upscaled preview into the footage's own latent "
                        "inside the region and keeps the footage everywhere else. Sample it with denoise around 0.4: "
                        "the region gets hi-res detail on the preview's composition and motion, and the strength mask "
                        "keeps everything outside the region untouched.",
            inputs=[io.Latent.Input("preview", tooltip="The preview latent, upscaled to the hi-res size (MiniMax H3 "
                                                       "Latent Upscale With Model)."),
                    io.Latent.Input("footage", tooltip="The hi-res footage from Frames to AV Latent, with the region "
                                                       "as strength.")],
            outputs=[io.Latent.Output(tooltip="The footage with the preview inside the region, to refine at denoise 0.4.")],
        )

    @classmethod
    def execute(cls, preview, footage) -> io.NodeOutput:
        for name, latent in (("preview", preview), ("footage", footage)):
            if not getattr(latent["samples"], "is_nested", False):
                raise ValueError("%s expects the joint MiniMax H3 AV latent (video and audio)" % name)
        up, _ = preview["samples"].tensors
        z, aud = footage["samples"].tensors
        if "noise_mask" not in footage:
            raise ValueError("footage needs a strength mask (connect strength on Frames to AV Latent)")
        if not getattr(footage["noise_mask"], "is_nested", False):
            raise ValueError("footage's strength mask was replaced by a plain mask (e.g. Set Latent Noise Mask); "
                             "connect the region to strength on Frames to AV Latent instead")
        vmask, amask = footage["noise_mask"].tensors
        if tuple(up.shape[2:]) != tuple(z.shape[2:]):
            raise ValueError("the upscaled preview is %s latent cells (t, h, w) but the footage is %s; upscale the preview "
                             "to the footage's size" % (tuple(up.shape[2:]), tuple(z.shape[2:])))
        m = vmask.to(z.device)
        mask_pos = m > 0
        video = torch.where(mask_pos, up.to(z), z)   # partly regenerated cells (m < 1) come from the preview as well
        share = float(mask_pos.sum()) / mask_pos.numel()
        info = "the preview replaces %.0f%% of the footage" % (share * 100)
        if share > 0.999:
            info += ("\n- the strength mask covers the whole frame, so all of the footage is replaced; connect the region "
                     "to strength on Frames to AV Latent")
        return io.NodeOutput({"samples": comfy.nested_tensor.NestedTensor((video, aud)),
                              "noise_mask": comfy.nested_tensor.NestedTensor((vmask, amask))}, ui=ui.PreviewText(info))


NODES = [EncodeFramesAV, RegionHiRes]
