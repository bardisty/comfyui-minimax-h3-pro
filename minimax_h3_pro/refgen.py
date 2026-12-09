import logging
import sys

import torch

import comfy.model_management
import comfy.utils
import nodes
from comfy_execution.graph import ExecutionBlocker
from comfy_api.latest import io, ui

VIEWS = {
    "front portrait": ("a front-facing head-and-shoulders portrait, the face turned straight to the camera, looking into "
                       "the lens with a calm, natural expression", "portrait"),
    "three-quarter left": ("a head-and-shoulders portrait with the head turned about 45 degrees toward the left side of the "
                           "frame, the eyes following the turn of the head", "portrait"),
    "three-quarter right": ("a head-and-shoulders portrait with the head turned about 45 degrees toward the right side of "
                            "the frame, the eyes following the turn of the head", "portrait"),
    "smiling front": ("a front-facing head-and-shoulders portrait, looking into the lens with a warm, natural smile that "
                      "shows the teeth slightly", "portrait"),
    "profile left": ("a head-and-shoulders portrait in full profile facing the left side of the frame", "portrait"),
    "profile right": ("a head-and-shoulders portrait in full profile facing the right side of the frame", "portrait"),
    "full length": ("a full-length standing portrait showing the whole figure from head to feet, arms relaxed at the "
                    "sides, facing the camera", "full"),
}
VIEW_CHOICES = ["off"] + list(VIEWS)
SIZES = {"portrait": (1344, 1792), "full": (1344, 1792)}  # 3:4, ~2.4 MP (H3-Image is tuned for a few megapixels); one size keeps the contact sheet aligned

PROMPT = ("Edit <Picture 1>. Keep {subject} from <Picture 1> exactly as they are: the same face, facial proportions and "
          "features, eye color, skin tone and skin texture, age, the same hairstyle and hair color, and the same clothing, "
          "jewelry and accessories, in the same colors as <Picture 1>. Remove every handwritten inscription, signature, "
          "dedication, stamp, caption, border and photo damage from <Picture 1>: the skin and clothing are clean and "
          "unmarked. The new image shows only {subject}, in front of a plain soft light-gray studio backdrop that is clean "
          "and blank, with soft, even portrait lighting. "
          "Live-action color photograph, sharp focus, natural skin texture, realistic. New framing: {view}.{extra}")


def _faceid():
    # Photo Finish's face model, if ComfyUI loaded that pack. ComfyUI names a pack's modules after its folder, which
    # depends on how it was installed, so match the end of the name. Identity scoring is a report extra: generation
    # works without it.
    for name, mod in list(sys.modules.items()):
        if name == "photo_finish.faceid" or name.endswith(".photo_finish.faceid"):
            if all(hasattr(mod, f) for f in ("detect", "embed", "crop_geometry")):
                return mod
            logging.warning("MiniMax H3 Pro: face scoring unavailable (this Photo Finish's face model is too old)")
    return None


def _face_embeddings(fid, img):
    faces = fid.detect(img)
    return fid.embed(img, [fid.crop_geometry(f) for f in faces]) if faces else None


def _largest_face(fid, img):
    faces = fid.detect(img)
    if not faces:
        return None
    face = max(faces, key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]))
    return fid.embed(img, [fid.crop_geometry(face)])[0]


TONES = ["auto", "color", "black and white"]
MAX_TONED_SCORE = 0.135


def _color_score(img, bins=16):
    """How far the photo is from black and white or toned (sepia). In a toned photo the color depends only on the
    brightness (a sepia print runs from brown shadows to cream highlights), so each pixel is compared with the average
    color per unit of brightness in its brightness bin. The score is the 95th percentile of that difference relative
    to brightness, leaving out the shadows, where scan noise is large relative to brightness. One tint for the whole
    photo can't separate faded color film from sepia, because a sepia print's tint shifts with brightness.

    Scores: 0.00 to 0.13 on scans of sepia prints, cabinet cards and tintypes; 0.14 to 0.40 on autochromes; 0.12 to
    0.65 on frames of a faded 1950 color film."""
    px = img.reshape(-1, 3)[::7].float()
    luma = (px * px.new_tensor([0.2126, 0.7152, 0.0722])).sum(-1)
    idx = (luma * bins).long().clamp(0, bins - 1)
    tint = (torch.zeros(bins, 3).index_add_(0, idx, px)
            / torch.zeros(bins).index_add_(0, idx, luma).clamp(min=1e-4)[:, None])
    rel = (px - luma[:, None] * tint[idx]).abs().max(dim=-1).values / luma.clamp(min=0.25)
    lit = rel[luma > 0.15]
    return float(torch.quantile(lit if lit.numel() else rel, 0.95))


def _photo_tint(img):
    """The photo's average color per unit of brightness, for re-toning the views."""
    luma = (img * img.new_tensor([0.2126, 0.7152, 0.0722])).sum(-1, keepdim=True)
    return img.mean(dim=(0, 1, 2)) / luma.mean().clamp(min=1e-4)


def _retone(ref, tint):
    luma = (ref * ref.new_tensor([0.2126, 0.7152, 0.0722])).sum(-1, keepdim=True)
    return (luma * tint.to(ref)).clamp(0.0, 1.0)


class GenerateCharacterReferences(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProGenerateReferences",
            display_name="Generate Character References (H3 Pro)",
            category="MiniMax H3 Pro",
            search_aliases=["minimax h3 pro", "reference views", "character sheet", "h3-image", "turnaround"],
            description="Makes up to three reference views of one person from a photo with "
                        "MiniMax H3-Image edits: the same face, hair and clothing at new angles or expressions, on a plain "
                        "backdrop. Connect them to the picture_2, picture_3... slots of Context-IR Prompt and Image + "
                        "References to Video. With the Photo Finish pack installed, each view is scored for identity against the photo.",
            inputs=[
                io.Image.Input("image", tooltip="The photo of the person (restore or colorize it first if it needs it)."),
                io.Model.Input("model", tooltip="minimax_h3_image_pruned_int8_convrot (UNETLoader)."),
                io.Clip.Input("clip", tooltip="qwen3vl_32b_minimax_h3 (CLIPLoader, type minimax): the same encoder as H3 video."),
                io.Vae.Input("vae", tooltip="minimax_h3_image_vae_fp16."),
                io.Boolean.Input("enabled", default=True,
                                 tooltip="Off: outputs nothing and generates nothing, so the video gets no generated refs."),
                io.String.Input("subject", default="the person",
                                tooltip="Who to keep when the photo shows several people, e.g. 'the woman on the left'. "
                                        "Run one node per person."),
                io.Combo.Input("view_1", options=VIEW_CHOICES, default="front portrait",
                               tooltip="The angle or expression of the view_1 output. Pick the views the video needs, e.g. a front "
                                       "view for a close-up. off: no view."),
                io.Combo.Input("view_2", options=VIEW_CHOICES, default="three-quarter left",
                               tooltip="The angle or expression of the view_2 output. off: no view."),
                io.Combo.Input("view_3", options=VIEW_CHOICES, default="smiling front",
                               tooltip="The angle or expression of the view_3 output. off: no view."),
                io.String.Input("extra", multiline=True, default="",
                                placeholder="Optional direction for every view, e.g. wearing the same pearl earrings",
                                tooltip="Optional extra direction added to every view, e.g. 'wearing the same pearl "
                                        "earrings'."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff,
                             control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="view_1 uses seed, view_2 seed + 1, view_3 seed + 2, so turning one view off "
                                     "doesn't change the others. Change it for new views."),
                io.Int.Input("steps", default=6, min=1, max=50, advanced=True,
                             tooltip="The distilled H3-Image checkpoint is made for 6 steps at cfg 1."),
                io.Combo.Input("tone", options=TONES, default="auto", advanced=True,
                               tooltip="H3-Image tends to colorize views of a black and white or sepia photo, and "
                                       "ref2va copies the views' color into the video, so such views are toned to "
                                       "match the photo. auto: tone them when the photo looks black and white or "
                                       "toned. color / black and white: skip the check, for when auto gets it wrong."),
            ],
            outputs=[io.Image.Output(display_name="view_1", tooltip="The view_1 image. Connect the views to the picture_2, picture_3... "
                                     "slots of Context-IR Prompt and Image + References to Video, the same view to the "
                                     "same slot on both."),
                     io.Image.Output(display_name="view_2", tooltip="The view_2 image (empty when view_2 is off)."),
                     io.Image.Output(display_name="view_3", tooltip="The view_3 image (empty when view_3 is off)."),
                     io.Image.Output(display_name="contact_sheet", tooltip="The views side by side, to check them."),
                     io.String.Output(display_name="report", tooltip="Tone and identity scores; also shown on the node.")],
        )

    @classmethod
    def execute(cls, image, model, clip, vae, enabled, subject, view_1, view_2, view_3, extra, seed,
                steps=6, tone="auto") -> io.NodeOutput:
        if not enabled:
            # refs stay None (the character_refs slots drop them); the contact sheet is blocked so its preview
            # node skips instead of crashing on an empty image
            return io.NodeOutput(None, None, None, ExecutionBlocker(None), "reference generation is off",
                                 ui=ui.PreviewText("reference generation is off"))
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning
        slots = [(k, v) for k, v in enumerate((view_1, view_2, view_3)) if v != "off"]
        views = [v for _, v in slots]
        if not views:
            return io.NodeOutput(None, None, None, ExecutionBlocker(None), "all three views are off",
                                 ui=ui.PreviewText("all three views are off"))
        src = image[:1, ..., :3]
        extra_text = (" " + extra.strip()) if extra.strip() else ""
        refs = []
        pbar = comfy.utils.ProgressBar(len(views))
        for k, view in slots:
            text, kind = VIEWS[view]
            w, h = SIZES[kind]
            prompt = PROMPT.format(subject=subject.strip() or "the person", view=text, extra=extra_text)
            cond, latent = MiniMaxH3ImageConditioning.execute(clip, prompt, w, h, vae=vae, images={"image_1": src}).args
            negative = nodes.ConditioningZeroOut().zero_out(cond)[0]
            out = nodes.common_ksampler(model, seed + k, steps, 1.0, "euler", "simple", cond, negative, latent)[0]
            decoded = vae.decode(out["samples"])
            if decoded.ndim == 5:  # [B, T, H, W, C] from a video-shaped VAE: one frame
                decoded = decoded[:, 0]
            refs.append(decoded[:1, ..., :3].clamp(0.0, 1.0).cpu())
            pbar.update(1)
        lines = ["%d reference%s of %s" % (len(refs), "" if len(refs) == 1 else "s", subject.strip() or "the person")]
        if tone == "auto":
            score = _color_score(src.cpu())
            toned = score < MAX_TONED_SCORE
            lines.append("photo color score %.3f (black and white or toned below %.3f): %s" % (
                score, MAX_TONED_SCORE, "views toned to match; set tone to color if the photo is in color" if toned
                else "views kept in color"))
        else:
            toned = tone == "black and white"
            lines.append("tone set to %s" % tone)
        if toned:
            tint = _photo_tint(src.cpu())
            refs = [_retone(r, tint) for r in refs]
        fid = _faceid()
        if fid is not None:
            with torch.no_grad():
                device = torch.device("cpu")
                # a photo of several people has several faces, and each view is scored against the one that it matches best
                anchors = _face_embeddings(fid, src[0].to(device))
                for (k, view), r in zip(slots, refs):
                    e = _largest_face(fid, r[0].to(device)) if anchors is not None else None
                    score = "no face found" if e is None else "%.3f" % float((anchors @ e).max())
                    lines.append("view_%d %-20s identity vs photo: %s" % (k + 1, view, score))
                if anchors is not None and len(anchors) > 1:
                    lines.append("(%d faces in the photo; each view is scored against the one it matches best)" % len(anchors))
            lines.append("(FaceNet cosine: same person ~0.6-0.95, different people usually < 0.4)")
        else:
            lines.append("identity scores need the Photo Finish pack's face model "
                         "(https://github.com/bardisty/comfyui-photo-finish)")
        report = "\n".join(lines)
        # each view stays on its own output (view_2 on view_2), with None where a view is off
        outs = [None] * 3
        for (k, _), r in zip(slots, refs):
            outs[k] = r
        sheet = torch.cat(refs, dim=2) if refs else None
        return io.NodeOutput(*outs, sheet, report, ui=ui.PreviewText(report))


NODES = [GenerateCharacterReferences]
