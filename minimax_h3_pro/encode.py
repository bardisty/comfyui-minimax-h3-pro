import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
from comfy_api.latest import io, ui

CATEGORY = "MiniMax H3 Pro"


def _mask_to_latent_grid(mask, latent_t, lat_h, lat_w):
    """[N, H, W] strength per frame (N = 17k+5) -> [1, 1, latent_t, lat_h, lat_w]. H3 packs the first frame alone and then
    groups of 4, so each latent frame takes the max over the frames it covers, and each cell the max over its pixels.
    """
    rows = []
    for k in range(latent_t):
        start = 17 * (k // 5) + (0, 1, 5, 9, 13)[k % 5]
        count = 1 if k % 5 == 0 else 4
        rows.append(mask[start:start + count].amax(0))
    m = torch.stack(rows)[:, None]
    m = F.adaptive_max_pool2d(m, (lat_h, lat_w))[:, 0]
    return m[None, None].clamp(0, 1)


class EncodeFramesAV(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProEncodeFrames",
            display_name="MiniMax H3 Pro: Frames to AV Latent",
            category=CATEGORY,
            description="VAE-encodes frames into the joint H3 latent for refining existing video (sampled with denoise "
                        "< 1). Any frame count works: it's padded up to H3's 17k+5 grid by repeating the last frame, and "
                        "the frames output gives the original count for trimming the decoded video (Image From Batch). "
                        "Optional per-region strength: H3 runs each 32 px patch at strength x sigma, so 0 keeps it "
                        "exactly, 1 refines it fully. Optional real audio, frozen, so the refine lip-syncs to the actual "
                        "soundtrack instead of an empty latent.",
            inputs=[io.Image.Input("frames"), io.Vae.Input("vae", tooltip="The H3 video VAE."),
                    io.Mask.Input("strength", optional=True,
                                  tooltip="Per-frame refine strength (0-1) at the frames' size, e.g. from Detail Strength "
                                          "Mask. Without it everything is refined."),
                    io.Audio.Input("audio", optional=True, tooltip="The shot's soundtrack (frozen, not regenerated)."),
                    io.Vae.Input("audio_vae", optional=True, tooltip="The H3 audio VAE, needed for audio.")],
            outputs=[io.Latent.Output(),
                     io.Int.Output(display_name="frames",
                                   tooltip="The input's frame count, before padding: trim the decoded video to it.")],
        )

    @classmethod
    def execute(cls, frames, vae, strength=None, audio=None, audio_vae=None) -> io.NodeOutput:
        from comfy_extras.nodes_minimax_h3 import AUDIO_LATENT_FPS, video_latent_t
        from .nodes import _encode_audio
        orig = frames.shape[0]
        n = max(5, orig + (5 - orig) % 17)
        if n > orig:
            frames = torch.cat([frames, frames[-1:].repeat(n - orig, 1, 1, 1)], 0)
        z = vae.encode(frames[..., :3]).float()
        if z.shape[2] != video_latent_t(n):
            raise ValueError("unexpected latent length %d for %d frames; is this the H3 video VAE?" % (z.shape[2], n))
        audio_t = round(n / 24 * AUDIO_LATENT_FPS)
        if audio is not None:
            if audio_vae is None:
                raise ValueError("audio needs the H3 audio VAE connected to audio_vae")
            aud = _encode_audio(audio_vae, audio, audio_t).float().to(z.device)
        else:
            aud = z.new_zeros((1, 32, 2, audio_t))
        if strength is not None:
            sm = strength.float()
            if sm.shape[0] < n:
                sm = torch.cat([sm, sm[-1:].repeat(n - sm.shape[0], 1, 1)], 0)
            vmask = _mask_to_latent_grid(sm[:n], z.shape[2], z.shape[3], z.shape[4]).to(z.device)
        else:
            vmask = torch.ones((1, 1) + tuple(z.shape[2:]), dtype=torch.float32, device=z.device)
        latent = {"samples": comfy.nested_tensor.NestedTensor((z, aud)),
                  "noise_mask": comfy.nested_tensor.NestedTensor((vmask, torch.zeros_like(aud)))}
        info = "%d frames" % orig if n == orig else "%d frames, padded to %d with the last frame" % (orig, n)
        return io.NodeOutput(latent, orig, ui=ui.PreviewText(info))


class RegionHiRes(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProRegionHiRes",
            display_name="MiniMax H3 Pro: Region Hi-Res Latent",
            category=CATEGORY,
            description="Second pass of a region regeneration: puts the upscaled preview into the footage's own latent "
                        "inside the region and keeps the footage everywhere else. Sample it with denoise around 0.4: "
                        "the region gets hi-res detail on the preview's composition and motion, and the strength mask "
                        "keeps everything outside the region untouched.",
            inputs=[io.Latent.Input("preview", tooltip="The preview latent, upscaled to the hi-res size (MiniMax H3 "
                                                       "Latent Upscale With Model)."),
                    io.Latent.Input("footage", tooltip="The hi-res footage from Frames to AV Latent, with the region "
                                                       "as strength.")],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, preview, footage) -> io.NodeOutput:
        up, _ = preview["samples"].tensors
        z, aud = footage["samples"].tensors
        if "noise_mask" not in footage:
            raise ValueError("footage needs a strength mask (connect strength on Frames to AV Latent)")
        vmask, amask = footage["noise_mask"].tensors
        if tuple(up.shape[2:]) != tuple(z.shape[2:]):
            raise ValueError("the upscaled preview is %s latent cells (t, h, w) but the footage is %s; upscale the preview "
                             "to the footage's size" % (tuple(up.shape[2:]), tuple(z.shape[2:])))
        m = vmask.to(z.device)
        video = torch.where(m > 0, up.to(z), z)   # partly regenerated cells (m < 1) come from the preview as well
        return io.NodeOutput({"samples": comfy.nested_tensor.NestedTensor((video, aud)),
                              "noise_mask": comfy.nested_tensor.NestedTensor((vmask, amask))})


NODES = [EncodeFramesAV, RegionHiRes]
