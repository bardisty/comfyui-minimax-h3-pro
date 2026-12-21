import hashlib
import logging
import sys

import torch

import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.sample
import comfy.samplers
import comfy.utils
import node_helpers
import nodes
from comfy_execution.graph import ExecutionBlocker
from comfy_api.latest import io, ui

from . import accelerate, progress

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


_CANVAS_MULTIPLE = 32
_IMAGE_REF_SHORT_EDGE = 1024
_IMAGE_REF_VAE_MAX_SHORT_EDGE = 2048
_CACHE = {}
_CACHE_MAX = 8


def _cache_get(key):
    return _CACHE.get(key)


def _cache_put(key, val):
    _CACHE.pop(key, None)
    _CACHE[key] = val
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.pop(next(iter(_CACHE)))


def _image_digest(img_cpu):
    t = img_cpu[:1, ..., :3].detach()
    if t.dtype != torch.float32:
        t = t.float()
    t = t.contiguous()
    h = hashlib.sha256()
    h.update(repr(tuple(t.shape)).encode())
    if t.numel():  # memoryview can't cast an empty view
        h.update(memoryview(t.numpy()).cast("B"))
    return h.hexdigest()


def _size_short_edge(width, height, low, high):
    scale = min(max(min(width, height), low), high) / min(width, height)
    return tuple(max(_CANVAS_MULTIPLE, round(side * scale / _CANVAS_MULTIPLE) * _CANVAS_MULTIPLE) for side in (width, height))


def _resize_to(image, size):
    if (image.shape[2], image.shape[1]) == size:
        return image[..., :3]
    samples = image[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, size[0], size[1], "lanczos", "disabled")
    return samples.movedim(1, -1)


def _encode_views_shared_prefix(clip, tokens_list):
    """Encode N views that share a common vision+text prefix in a single 50-layer pass over Qwen3-VL-32B.

    Returns a list of ComfyUI conditioning lists `[[cond, cond_dict]]`, or None if the CLIP model/tokens
    don't match the fast single-pass prerequisites (caller falls back to per-view `encode_from_tokens_scheduled`).
    """
    n = len(tokens_list)
    if n < 2 or clip.patcher.forced_hooks is not None or clip.layer_idx is not None:
        return None
    cond_model = clip.cond_stage_model
    clip_name = getattr(cond_model, "clip", None)
    sub = getattr(cond_model, clip_name, None) if clip_name else None
    if sub is None or sub.layer != "last" or sub.enable_attention_masks or sub.return_attention_masks or sub.zero_out_masked:
        return None
    transformer = getattr(sub, "transformer", None)
    llama = getattr(transformer, "model", None)
    if (transformer is None or llama is None or llama.norm is not None
            or not hasattr(transformer, "build_image_inputs")
            or not hasattr(llama, "layers") or not hasattr(llama, "compute_freqs_cis")):
        return None

    seqs = []
    for toks in tokens_list:
        chunks = toks.get(clip_name) if isinstance(toks, dict) else None
        if not chunks or len(chunks) != 1:
            return None
        seq = chunks[0]
        if any(w != 1.0 for _, w in seq):
            return None
        seqs.append(seq)

    min_len = min(len(s) for s in seqs)
    l_raw = 0
    while l_raw < min_len:
        t0 = seqs[0][l_raw][0]
        if isinstance(t0, int):
            if not all(isinstance(s[l_raw][0], int) and s[l_raw][0] == t0 for s in seqs[1:]):
                break
        elif isinstance(t0, dict) and t0.get("type") == "image":
            d0 = t0.get("data")
            if not all(isinstance(s[l_raw][0], dict) and s[l_raw][0].get("type") == "image" and s[l_raw][0].get("data") is d0 for s in seqs[1:]):
                break
        else:
            break
        l_raw += 1

    if l_raw == min_len:
        l_raw -= 1
    if l_raw <= 0:
        return None
    # Suffixes must be pure text token IDs (all images live inside the shared prefix).
    for s in seqs:
        if len(s) <= l_raw or any(not isinstance(tok, int) for tok, _ in s[l_raw:]):
            return None

    from comfy.ldm.modules.attention import optimized_attention_for_device
    from comfy.text_encoders.llama import rope_matrix
    from comfy.text_encoders.minimax import token_tags_from_embeds_info
    from comfy.text_encoders.qwen_vl import qwen2vl_mrope_position_ids

    cond_model.reset_clip_options()
    clip.load_model(tokens_list[0])
    device = clip.patcher.load_device
    cond_model.set_clip_options({"execution_device": device})
    out_device = comfy.model_management.intermediate_device()

    with torch.no_grad(), comfy.model_management.cuda_device_context(device):
        prefix_embeds, _, _, embeds_info = sub.process_tokens([[tok for tok, _ in seqs[0][:l_raw]]], device)
        p_len = prefix_embeds.shape[1]
        suf_lens = [len(s) - l_raw for s in seqs]
        s_max = max(suf_lens)
        pad_id = sub.special_tokens["pad"]
        suf_ids = torch.full((n, s_max), pad_id, device=device, dtype=torch.long)
        for v, s in enumerate(seqs):
            suf_ids[v, :suf_lens[v]] = torch.tensor([tok for tok, _ in s[l_raw:]], device=device, dtype=torch.long)
        suf_embeds = transformer.get_input_embeddings()(suf_ids, out_dtype=torch.float32)

        _, visual_pos_masks, deepstack_embeds = transformer.build_image_inputs(prefix_embeds, embeds_info)
        full_pos = qwen2vl_mrope_position_ids(embeds_info, p_len + s_max, device)
        if full_pos is not None:
            pre_pos, suf_pos = full_pos[:, :p_len], full_pos[:, p_len:]
        else:
            pre_pos = torch.arange(0, p_len, device=device).unsqueeze(0)
            suf_pos = torch.arange(p_len, p_len + s_max, device=device).unsqueeze(0)

        pre_freqs = rope_matrix(llama.compute_freqs_cis(pre_pos, device))
        suf_freqs = rope_matrix(llama.compute_freqs_cis(suf_pos, device))
        neg_inf = torch.finfo(prefix_embeds.dtype).min / 4
        pre_mask = torch.empty(p_len, p_len, dtype=prefix_embeds.dtype, device=device).fill_(neg_inf).triu_(1) if p_len > 1 else None
        suf_mask = torch.zeros(s_max, p_len + s_max, dtype=suf_embeds.dtype, device=device)
        if s_max > 1:
            suf_mask[:, p_len:].fill_(neg_inf).triu_(1)
        opt_attn_pre = optimized_attention_for_device(device, mask=pre_mask is not None, small_input=True)
        opt_attn_suf = optimized_attention_for_device(device, mask=True, small_input=True)

        x_pre = prefix_embeds
        x_suf = suf_embeds
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(
            list(llama.layers), device, {"prefetch_dynamic_vbars": False}
        )
        try:
            for i, layer in enumerate(llama.layers):
                comfy.model_management.throw_exception_if_processing_interrupted()

                def core():
                    nonlocal x_pre, x_suf
                    x_pre_out, pre_kv = layer(
                        x=x_pre,
                        attention_mask=pre_mask,
                        freqs_cis=pre_freqs,
                        optimized_attention=opt_attn_pre,
                        past_key_value=(),
                    )
                    x_pre = x_pre_out
                    k_pre, v_pre, k_len = pre_kv
                    x_suf_out, _ = layer(
                        x=x_suf,
                        attention_mask=suf_mask,
                        freqs_cis=suf_freqs,
                        optimized_attention=opt_attn_suf,
                        past_key_value=(k_pre.expand(n, -1, -1, -1), v_pre.expand(n, -1, -1, -1), k_len),
                    )
                    x_suf = x_suf_out

                comfy.model_prefetch.prefetch_queue_pop(
                    prefetch_queue, device, layer, x_pre.dtype, core=core, enable_graph=False, malloc_scope="block",
                )
                if deepstack_embeds is not None and i < len(deepstack_embeds):
                    x_pre[visual_pos_masks] = x_pre[visual_pos_masks] + deepstack_embeds[i].to(x_pre)
        finally:
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")

        conds = []
        for v, s_len in enumerate(suf_lens):
            c = torch.cat([x_pre, x_suf[v:v + 1, :s_len]], dim=1).float().to(out_device)
            tags = token_tags_from_embeds_info(p_len + s_len, embeds_info)
            d = {"pooled_output": None, "minimax_token_tags": tags}
            clip.add_hooks_to_dict(d)
            conds.append([[c, d]])
        return conds


def _run_h3_image_block_views(block, hs, t_emb, mod_segs, rope_freqs_list, view_opts, bi):
    """Run one H3-Image DiT block over all views while its weights are resident in VRAM.

    Keeps peak activation memory at batch-1 size so DynamicVRAM keeps maximum block residency,
    while sharing `adaln_proj(t_emb)`, hoisted weight/LoRA casts, and fused INT8 residual epilogues
    across all views. Bit-exact to stock `DiTBlock`.
    """
    n = len(hs)
    dtype = hs[0].dtype
    device = hs[0].device
    ck = accelerate._kitchen()

    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)
    sc1_raw = 1.0 + scale_msa.to(dtype) if scale_msa.shape[0] <= 64 else None
    sh1_tbl = shift_msa.to(dtype) if shift_msa.shape[0] <= 64 else None
    gt1_tbl = gate_msa.to(dtype) if gate_msa.shape[0] <= 64 else None

    can_fast_attn = accelerate._can_chunk_dense_attn(block.attn, hs[0], rope_freqs_list[0], ck)
    if can_fast_attn:
        attn = block.attn
        heads, head_dim = attn.heads, attn.head_dim
        inner = heads * head_dim
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=device)
        container = comfy.ldm.modules.attention.AttentionTensorContainer
        opt_attn = comfy.ldm.modules.attention.optimized_attention

        with accelerate._cast_linear_pair_once(attn.qkv_proj, attn.out_proj, hs[0], loop_ops=(block.norm1,)) as (qkv_prep, out_prep):
            for v in range(n):
                x = hs[v]
                segs = mod_segs[v]
                vo = view_opts[v]
                vo["block_index"] = bi
                length = x.shape[0]

                h = block.norm1(x)
                for a, b, row in segs:
                    sc = sc1_raw[row] if sc1_raw is not None else (1.0 + scale_msa[row].to(dtype))
                    sh = sh1_tbl[row] if sh1_tbl is not None else shift_msa[row].to(dtype)
                    h[a:b].mul_(sc).add_(sh)
                qkv = accelerate._linear_call(attn.qkv_proj, qkv_prep, h)
                del h
                q, k, val = qkv.split(inner, dim=-1)
                val = val.view(length, heads, head_dim)
                q = q.view(1, length, heads, head_dim)
                k = k.view(1, length, heads, head_dim)
                rf = rope_freqs_list[v]
                ck.rms_rope_split_half_(q, k, rf, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rf.shape[-3] * 2)
                q = q[0]
                k = k[0]
                qc = container(q.transpose(0, 1).unsqueeze(0))
                kc = container(k.transpose(0, 1).unsqueeze(0))
                vc = container(val.transpose(0, 1).unsqueeze(0))
                del qkv, q, k, val
                out = opt_attn(
                    qc, kc, vc, heads, preferred_attention=attn.comfy_attention, mask=None,
                    skip_reshape=True, transformer_options=vo,
                ).squeeze(0)
                if len(segs) == 1 and isinstance(segs[0][2], int):
                    row = segs[0][2]
                    gt = gt1_tbl[row] if gt1_tbl is not None else gate_msa[row].to(dtype)
                    res = accelerate._linear_call(attn.out_proj, out_prep, out, residual=x, residual_scale=gt)
                    if res.data_ptr() != x.data_ptr():
                        x.copy_(res)
                else:
                    proj = accelerate._linear_call(attn.out_proj, out_prep, out)
                    for a, b, row in segs:
                        gt = gt1_tbl[row] if gt1_tbl is not None else gate_msa[row].to(dtype)
                        x[a:b].addcmul_(proj[a:b], gt)
                    del proj
                del out
    else:
        for v in range(n):
            x = hs[v]
            segs = mod_segs[v]
            vo = view_opts[v]
            vo["block_index"] = bi
            h = block.norm1(x)
            for a, b, row in segs:
                sc = sc1_raw[row] if sc1_raw is not None else (1.0 + scale_msa[row].to(dtype))
                sh = sh1_tbl[row] if sh1_tbl is not None else shift_msa[row].to(dtype)
                h[a:b].mul_(sc).add_(sh)
            attn_out = block.attn(h, rope_freqs=rope_freqs_list[v], transformer_options=vo)
            del h
            for a, b, row in segs:
                gt = gt1_tbl[row] if gt1_tbl is not None else gate_msa[row].to(dtype)
                x[a:b].addcmul_(attn_out[a:b], gt)
            del attn_out

    sc2_raw = 1.0 + scale_mlp.to(dtype) if scale_mlp.shape[0] <= 64 else None
    sh2_tbl = shift_mlp.to(dtype) if shift_mlp.shape[0] <= 64 else None
    gt2_tbl = gate_mlp.to(dtype) if gate_mlp.shape[0] <= 64 else None
    fc1, fc2 = block.mlp.fc1, block.mlp.fc2
    with accelerate._cast_linear_pair_once(fc1, fc2, hs[0], loop_ops=(block.norm2,)) as (fc1_prep, fc2_prep):
        for v in range(n):
            x = hs[v]
            segs = mod_segs[v]
            h = block.norm2(x)
            for a, b, row in segs:
                sc = sc2_raw[row] if sc2_raw is not None else (1.0 + scale_mlp[row].to(dtype))
                sh = sh2_tbl[row] if sh2_tbl is not None else shift_mlp[row].to(dtype)
                h[a:b].mul_(sc).add_(sh)
            f1 = accelerate._linear_call(fc1, fc1_prep, h)
            del h
            if len(segs) == 1 and isinstance(segs[0][2], int):
                row = segs[0][2]
                gt = gt2_tbl[row] if gt2_tbl is not None else gate_mlp[row].to(dtype)
                res = accelerate._linear_call(fc2, fc2_prep, f1, "swiglu", residual=x, residual_scale=gt)
                del f1
                if res.data_ptr() != x.data_ptr():
                    x.copy_(res)
            else:
                mc = accelerate._linear_call(fc2, fc2_prep, f1, "swiglu")
                del f1
                for a, b, row in segs:
                    gt = gt2_tbl[row] if gt2_tbl is not None else gate_mlp[row].to(dtype)
                    x[a:b].addcmul_(mc[a:b], gt)
                del mc


def _has_patcher_entries(mapping):
    """True when a ComfyUI `wrappers` or `callbacks` dict (`{type: {key: [fn, ...]}}`) has any non-empty list."""
    if not isinstance(mapping, dict):
        return False
    for by_key in mapping.values():
        if isinstance(by_key, dict):
            if any(by_key.values()):
                return True
        elif by_key:
            return True
    return False


def _sample_views_batched(model, slots, sizes, conds, ref_latent, refs_block, seed, steps, pbar):
    """Run Euler sampling for all views together so each 400 MB H3-Image DiT block streams through VRAM once per step.

    Produces the exact same per-view noise (`seed + k`) and Euler updates as calling `common_ksampler` per view.
    Returns a list of latent tensors `[1, 24, 1, H/16, W/16]` on intermediate_device, or None if ineligible.
    """
    n = len(slots)
    if n < 2:
        return None
    try:
        from comfy.ldm.minimax.model import (
            MiniMaxH3ImageModel, PackedLayout, SEG_TAG, VISUAL_COND_TIMESTEP,
            _tag_runs, patchify_video, rope_rotation_table, unpatchify_video,
        )
        from comfy.model_base import MiniMaxH3Image
    except Exception:
        return None

    dm = model.get_model_object("diffusion_model")
    if not isinstance(model.model, MiniMaxH3Image) or not isinstance(dm, MiniMaxH3ImageModel):
        return None

    # If Fast Sampling (H3 Pro) was wired upstream, strip it so batched multi-view sampling still takes the fast path.
    model, _ = accelerate.strip_h3_acceleration(model)

    opts = model.model_options
    if (opts.get("model_function_wrapper") is not None
            or opts.get("sampler_cfg_function") is not None
            or opts.get("sampler_post_cfg_function") is not None
            or opts.get("disable_cfg1_optimization", False)):
        return None
    t_opts = opts.get("transformer_options", {})
    if t_opts.get("patches_replace", {}).get("dit") or t_opts.get("patches"):
        return None
    if (_has_patcher_entries(getattr(model, "wrappers", None))
            or _has_patcher_entries(t_opts.get("wrappers"))
            or _has_patcher_entries(getattr(model, "callbacks", None))
            or _has_patcher_entries(t_opts.get("callbacks"))):
        return None
    # seamless tiling and attached models (multi-GPU clones and the like) are handled by the stock sampler only
    if t_opts.get("seamless_tiling") or any((getattr(model, "additional_models", None) or {}).values()):
        return None
    # hook LoRAs (Set CLIP Hooks and the like) are applied by the stock sampler, which this path bypasses
    if (getattr(model, "hook_patches", None) or getattr(model, "forced_hooks", None)
            or any(c and isinstance(c[0][1], dict) and c[0][1].get("hooks") for c in conds)):
        return None

    mm = comfy.model_management
    out_device = mm.intermediate_device()
    device = model.load_device
    dtype = model.model.get_dtype_inference()
    model_sampling = model.get_model_object("model_sampling")
    sigmas_cpu = comfy.samplers.calculate_sigmas(model_sampling, "simple", steps).cpu()

    sample_shape = (1, 24, 1, sizes[0][1] // 16, sizes[0][0] // 16)
    mem_req = model.memory_required(sample_shape)
    mm.load_models_gpu([model], memory_required=mem_req, minimum_memory_required=mem_req)

    with torch.no_grad(), mm.cuda_device_context(device):
        model.pre_run()
        try:
            sigmas = sigmas_cpu.to(device)
            base_opts = dict(t_opts)
            base_opts["prefetch_dynamic_vbars"] = model.is_dynamic()
            base_opts["sample_sigmas"] = sigmas
            has_builtin_attn = bool(dm.blocks and getattr(getattr(dm.blocks[0].attn, "comfy_attention", None), "function", None) is not None)
            if not has_builtin_attn and not accelerate._has_external_attn_override(base_opts):
                int8_fn = accelerate._dense_int8_attention(device)
                if int8_fn is not None:
                    def _int8_override(_, *a, **kw):
                        return int8_fn(*a, **kw)
                    if getattr(int8_fn, "container_function", None) is not None:
                        _int8_override.container_function = int8_fn.container_function
                    _int8_override._h3pro_int8_attn = True
                    base_opts["optimized_attention_override"] = _int8_override

            xs = []
            orig_shapes = []
            texts = []
            tags_list = []
            layouts = []
            rope_freqs_list = []
            cond_rows_list = []
            img_updates = []
            view_opts = []

            for v, ((k, _), (w, h), cond) in enumerate(zip(slots, sizes, conds)):
                lat = torch.zeros([1, 24, 1, h // 16, w // 16], device=out_device)
                lat = comfy.sample.fix_empty_latent_channels(model, lat)
                noise = comfy.sample.prepare_noise(lat, (seed + k) % (1 << 64)).to(device=device, dtype=torch.float32)
                lat_in = model.model.process_latent_in(lat.to(device=device, dtype=torch.float32))
                x_v = model_sampling.noise_scaling(sigmas[0], noise, lat_in, max_denoise=True)
                xs.append(x_v)
                orig_shapes.append((x_v.shape[3], x_v.shape[4]))

                text_v = dm.preprocess_text_embeds(cond[0][0].to(device=device, dtype=dtype))
                texts.append(text_v[0])
                tags_list.append(cond[0][1].get("minimax_token_tags"))

                lat_h = (h // 16 + 1) // 2 * 2
                lat_w = (w // 16 + 1) // 2 * 2
                layout_v = PackedLayout(text_v.shape[1], 1, lat_h, lat_w, 0, refs=refs_block)
                layouts.append(layout_v)
                rope_freqs_list.append(rope_rotation_table(dm.rope_freqs(layout_v.position_ids, device), dtype))
                cond_rows_list.append(dm._cond_video_rows({"cond_video_latents": [ref_latent], "seed": (seed + k) % (1 << 64)}, device))
                img_updates.append(layout_v.img_update.to(device))
                vo = dict(base_opts)
                vo["minimax_h3_layout"] = layout_v
                view_opts.append(vo)

            compile_allocs = comfy.model_prefetch.malloc_graph_enabled(device)
            n_steps = len(sigmas) - 1

            def _step_forward(sigma, sigma_val, t_val, unique_t, t_row, mod_segs):
                t_emb = dm._time_embedding(unique_t, device, dtype)
                hs = []
                pad_shapes = []
                for v in range(n):
                    xc = model_sampling.calculate_input(sigma, xs[v]).to(dtype)
                    xc = comfy.ldm.common_dit.pad_to_patch_size(xc, dm.patch_size)
                    pad_shapes.append((xc.shape[2], xc.shape[3], xc.shape[4]))
                    video_rows = patchify_video(xc.to(torch.float32), dm.patch_size)
                    cond_rows = cond_rows_list[v]
                    if cond_rows is not None:
                        iu = img_updates[v]
                        all_rows = torch.empty(iu.shape[0], video_rows.shape[1], dtype=torch.float32, device=device)
                        all_rows[~iu] = cond_rows
                        all_rows[iu] = video_rows
                    else:
                        all_rows = video_rows
                    video_embed = dm.video_patch_proj(all_rows).to(dtype)
                    h_v = torch.empty(layouts[v].seq_len, dm.hidden_size, dtype=dtype, device=device)
                    voff = 0
                    for a, b, kind in layouts[v].segments:
                        seg_len = b - a
                        if kind == "text":
                            h_v[a:b] = texts[v]
                        else:
                            h_v[a:b] = video_embed[voff:voff + seg_len]
                            voff += seg_len
                    hs.append(h_v)

                prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(dm.blocks), device, base_opts)
                for bi, block in enumerate(dm.blocks):
                    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
                    _run_h3_image_block_views(block, hs, t_emb, mod_segs, rope_freqs_list, view_opts, bi)
                comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")

                raw_outs = []
                for v in range(n):
                    va, vb, _ = layouts[v].segments[-1]
                    pred_v, = dm.final_layer(hs[v], t_emb, (va, vb, t_row[t_val]), None, sigma_val, sigmas, (dm.pdd_sigmas,))
                    lt, lh, lw = pad_shapes[v]
                    oh, ow = orig_shapes[v]
                    raw_outs.append(-unpatchify_video(pred_v, lt, lh // 2, lw // 2, dm.latents_dim, dm.patch_size)[:, :, :, :oh, :ow].to(dtype))
                return raw_outs

            for s in range(n_steps):
                sigma = sigmas[s]
                sigma_next = sigmas[s + 1]
                t_tensor = model_sampling.timestep(sigma).float()
                sigma_val = float(t_tensor.flatten()[0]) / 1000.0
                t_val = 1.0 - sigma_val
                seg_t = {"text": t_val, "video": t_val, "ref_img": max(t_val, VISUAL_COND_TIMESTEP)}
                unique_t = sorted({seg_t[kind] for _, _, kind in layouts[0].segments})
                t_row = {val: idx for idx, val in enumerate(unique_t)}

                mod_segs = []
                for v in range(n):
                    ms = []
                    for a, b, kind in layouts[v].segments:
                        row_base = t_row[seg_t[kind]] * 3
                        if kind == "text" and tags_list[v] is not None:
                            ms.extend(_tag_runs(a, b, row_base, tags_list[v]))
                        else:
                            ms.append((a, b, row_base + SEG_TAG[kind]))
                    mod_segs.append(ms)

                if compile_allocs:
                    model_outs = [torch.empty_like(x_v, dtype=dtype) for x_v in xs]
                    with comfy.model_prefetch.malloc_graph_scope(device):
                        graph_outs = _step_forward(sigma, sigma_val, t_val, unique_t, t_row, mod_segs)
                        for v in range(n):
                            model_outs[v].copy_(graph_outs[v])
                        del graph_outs
                else:
                    model_outs = _step_forward(sigma, sigma_val, t_val, unique_t, t_row, mod_segs)

                dt = sigma_next - sigma
                for v in range(n):
                    denoised = model_sampling.calculate_denoised(sigma, model_outs[v].float(), xs[v])
                    d = (xs[v] - denoised) / sigma
                    xs[v] = xs[v] + d * dt
                mm.throw_exception_if_processing_interrupted()
                pbar.update(1)

            return [model.model.process_latent_out(x_v).to(out_device) for x_v in xs]
        finally:
            try:
                comfy.model_prefetch.cleanup_prefetch_queues()
            finally:
                model.cleanup()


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
            hidden=[io.Hidden.unique_id, io.Hidden.extra_pnginfo],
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
        # first, so a failure before the first real stage shows as one, not as the last run's report
        progress.say(cls, "starting")
        if not enabled:
            # refs stay None (the character_refs slots drop them); the contact sheet is blocked so its preview
            # node skips instead of crashing on an empty image
            return io.NodeOutput(None, None, None, ExecutionBlocker(None), "reference generation is off",
                                 ui=ui.PreviewText("reference generation is off"))
        slots = [(k, v) for k, v in enumerate((view_1, view_2, view_3)) if v != "off"]
        views = [v for _, v in slots]
        if not views:
            return io.NodeOutput(None, None, None, ExecutionBlocker(None), "all three views are off",
                                 ui=ui.PreviewText("all three views are off"))
        src = image[:1, ..., :3]
        src_cpu = src.cpu()
        digest = _image_digest(src_cpu)
        subject_text = subject.strip() or "the person"
        extra_text = (" " + extra.strip()) if extra.strip() else ""

        prompts = []
        sizes = []
        for _, view in slots:
            text, kind = VIEWS[view]
            sizes.append(SIZES[kind])
            prompts.append(PROMPT.format(subject=subject_text, view=text, extra=extra_text))

        progress.say(cls, "encoding the photo (VAE)")
        sw, sh = src.shape[2], src.shape[1]
        vision_img = _resize_to(src, _size_short_edge(sw, sh, _IMAGE_REF_SHORT_EDGE, _IMAGE_REF_SHORT_EDGE))
        vae_key = ("ref_z", id(getattr(vae, "first_stage_model", vae)), digest)
        ref_z = _cache_get(vae_key)
        if ref_z is None:
            vae_img = _resize_to(src, _size_short_edge(sw, sh, _IMAGE_REF_SHORT_EDGE, _IMAGE_REF_VAE_MAX_SHORT_EDGE))
            ref_z = vae.encode(vae_img)
            _cache_put(vae_key, ref_z)
        refs_block = [{"kind": "image", "latent_h": ref_z.shape[-2], "latent_w": ref_z.shape[-1], "latent": ref_z}]

        progress.say(cls, "encoding %d view prompt%s (Qwen3-VL-32B)" % (len(slots), "" if len(slots) == 1 else "s"))
        tokens_list = [clip.tokenize(p, images=[vision_img], picture_label="Picture %d: ") for p in prompts]
        conds = None
        if len(slots) >= 2:
            try:
                conds = _encode_views_shared_prefix(clip, tokens_list)
            except Exception as e:
                logging.warning("MiniMax H3 Pro: shared-prefix CLIP encoding fell back to sequential (%s)", e)
                conds = None
        if conds is None:
            conds = [clip.encode_from_tokens_scheduled(toks) for toks in tokens_list]
        conds = [node_helpers.conditioning_set_values(c, {"minimax_refs": refs_block}) for c in conds]

        progress.say(cls, "rendering %d view%s with H3-Image" % (len(slots), "" if len(slots) == 1 else "s"))
        latents = None
        if len(slots) >= 2:
            try:
                latents = _sample_views_batched(model, slots, sizes, conds, ref_z, refs_block, seed, steps,
                                                comfy.utils.ProgressBar(steps))
            except Exception as e:
                logging.warning("MiniMax H3 Pro: batched H3-Image sampling fell back to sequential (%s)", e)
                latents = None
        if latents is None:
            pbar = comfy.utils.ProgressBar(len(slots))
            fast_model = accelerate.apply_h3_acceleration(model, mode="dense int8", enable_sparse=False)
            latents = []
            out_dev = comfy.model_management.intermediate_device()
            for (k, _), (w, h), cond in zip(slots, sizes, conds):
                latent = {"samples": torch.zeros([1, 24, 1, h // 16, w // 16], device=out_dev)}
                negative = nodes.ConditioningZeroOut().zero_out(cond)[0]
                out = nodes.common_ksampler(fast_model, (seed + k) % (1 << 64), steps, 1.0, "euler", "simple", cond, negative, latent)[0]
                latents.append(out["samples"])
                pbar.update(1)

        progress.say(cls, "decoding the views (VAE)")
        refs = []
        if len(latents) > 1 and len({tuple(z.shape) for z in latents}) == 1:
            try:
                decoded = vae.decode(torch.cat(latents, dim=0))
                if decoded.ndim == 5:
                    decoded = decoded[:, 0]
                decoded = decoded[..., :3].clamp(0.0, 1.0).cpu()
                refs = [decoded[i:i + 1] for i in range(len(latents))]
            except Exception as e:
                logging.warning("MiniMax H3 Pro: batched VAE decode fell back to sequential (%s)", e)
                refs = []
        if not refs:
            for z in latents:
                decoded = vae.decode(z)
                if decoded.ndim == 5:  # [B, T, H, W, C] from a video-shaped VAE: one frame
                    decoded = decoded[:, 0]
                refs.append(decoded[:1, ..., :3].clamp(0.0, 1.0).cpu())

        lines = ["%d reference%s of %s" % (len(refs), "" if len(refs) == 1 else "s", subject_text)]
        if tone == "auto":
            score_key = ("color_score", digest)
            score = _cache_get(score_key)
            if score is None:
                score = _color_score(src_cpu)
                _cache_put(score_key, score)
            toned = score < MAX_TONED_SCORE
            lines.append("photo color score %.3f (black and white or toned below %.3f): %s" % (
                score, MAX_TONED_SCORE, "views toned to match; set tone to color if the photo is in color" if toned
                else "views kept in color"))
        else:
            toned = tone == "black and white"
            lines.append("tone set to %s" % tone)
        if toned:
            tint_key = ("photo_tint", digest)
            tint = _cache_get(tint_key)
            if tint is None:
                tint = _photo_tint(src_cpu)
                _cache_put(tint_key, tint)
            refs = [_retone(r, tint) for r in refs]
        fid = _faceid()
        if fid is not None:
            progress.say(cls, "scoring each view against the photo")
            with torch.no_grad():
                device = torch.device("cpu")
                # a photo of several people has several faces, and each view is scored against the one that it matches best
                anchor_key = ("face_anchors", id(fid), digest)
                anchors = _cache_get(anchor_key)
                if anchors is None:
                    anchors = _face_embeddings(fid, src_cpu[0].to(device))
                    _cache_put(anchor_key, anchors)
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
