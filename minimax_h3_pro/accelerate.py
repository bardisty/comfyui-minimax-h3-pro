"""Acceleration patches for MiniMax H3 DiT models (video and image).

All optimizations preserve output quality and chain cleanly with upstream model patches (ControlNet, LoRAs,
user-selected attention backends):

1. Run-length encoding (RLE) of masked `mod_segments`: when `denoise_mask` is used (first-frame lock, Viggle
   latent hold, region refine), stock `MiniMaxH3Model` indexes modulation vectors with a full `[N_video]`
   LongTensor 200 times per step, materializing gigabytes of temporary tensors. Compressing contiguous runs to
   scalar indices eliminates this overhead bit-exactly.
2. Fused RMSNorm + AdaLN (`comfy_kitchen.rms_adaln`) with FP32 effective-scale calculation, plus chunked MLP
   and fused INT8 residual epilogues (`comfy.ops.linear_input_act(..., residual=..., residual_scale=...)`).
   Chunking the MLP avoids a ~5-7 GB activation spike on hi-res clips (preventing OOM and DynamicVRAM thrashing).
3. Fast attention: `comfy_kitchen` INT8 dense attention (matching H3-Image's built-in attention config) and,
   in `auto` mode on long video sequences (>= 12288 tokens), training-free adaptive block-sparse attention
   (`comfy_kitchen.sol_attn_chunked`) with exact conditioning/reference KV sinks, exact dense audio rows,
   256 augmented top tokens, and dense INT8 early steps so global structure and audio stay intact.
"""

import inspect
import logging

import torch

import comfy.ldm.modules.attention
import comfy.model_management as mm
import comfy.model_prefetch
import comfy.ops
import comfy.patcher_extension
from comfy_api.latest import io, ui

CATEGORY = "MiniMax H3 Pro"
ACCEL_KEY = "h3pro_accel"
MODES = ["auto", "dense int8", "off (stock)"]
CHUNK_SIZE = 8192
MIN_SPARSE_TOKENS = 12288
SOL_TAU = 1.3
SOL_EXTRA_TOKENS = 256
DENSE_STEP_FRACTION = 0.2


def _kitchen():
    try:
        import comfy_kitchen as ck
        return ck
    except Exception:
        return None


def _h3_diffusion_model(model):
    """Return the underlying `MiniMaxH3Model` (video or image), or None."""
    try:
        from comfy.ldm.minimax.model import MiniMaxH3Model
    except Exception:
        return None
    get_obj = getattr(model, "get_model_object", None)
    if get_obj is None:
        return None
    dm = get_obj("diffusion_model")
    return dm if isinstance(dm, MiniMaxH3Model) else None


def _is_image_model(model):
    dm = _h3_diffusion_model(model)
    if dm is None:
        return False
    try:
        from comfy.ldm.minimax.model import MiniMaxH3ImageModel
        return isinstance(dm, MiniMaxH3ImageModel)
    except Exception:
        return getattr(dm, "audio_latents_dim", None) is None


def _is_our_attn_override(fn):
    return bool(getattr(fn, "_h3pro_int8_attn", False))


def _has_external_attn_override(t_opts):
    fn = t_opts.get("optimized_attention_override")
    return fn is not None and not _is_our_attn_override(fn)


def get_acceleration_info(model):
    """Return the active H3 Pro acceleration config dict on `model`, or None."""
    dit = model.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
    for fn in dit.values():
        info = getattr(fn, "_h3pro_accel_info", None)
        if info is not None:
            return dict(info)
    return None


def strip_h3_acceleration(model):
    """Return `(clean_model, accel_info)` with H3 Pro's acceleration patches removed, or `(model, None)` if absent."""
    info = get_acceleration_info(model)
    if info is None:
        return model, None

    m = model.clone()
    t_opts = m.model_options.get("transformer_options", {})
    patches_replace = t_opts.get("patches_replace")
    if isinstance(patches_replace, dict) and isinstance(patches_replace.get("dit"), dict):
        dit = patches_replace["dit"]
        for k in list(dit):
            fn = dit[k]
            if hasattr(fn, "_h3pro_accel_prev"):
                prev = fn._h3pro_accel_prev
                if prev is None:
                    dit.pop(k, None)
                else:
                    dit[k] = prev
        if not dit:
            patches_replace.pop("dit", None)
        if not patches_replace:
            t_opts.pop("patches_replace", None)

    if _is_our_attn_override(t_opts.get("optimized_attention_override")):
        t_opts.pop("optimized_attention_override", None)

    m.remove_callbacks_with_key(comfy.patcher_extension.CallbacksMP.ON_CLEANUP, ACCEL_KEY)
    if not m.callbacks.get(comfy.patcher_extension.CallbacksMP.ON_CLEANUP):
        m.callbacks.pop(comfy.patcher_extension.CallbacksMP.ON_CLEANUP, None)
    m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, ACCEL_KEY)
    if not m.wrappers.get(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE):
        m.wrappers.pop(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, None)
    return m, info


def _rle_mod_segments(mod_segments, max_runs=64):
    """Compress 1D LongTensor entries in `mod_segments` into contiguous scalar `(start, stop, int)` runs."""
    has_tensor = any(isinstance(row, torch.Tensor) for _, _, row in mod_segments)
    if not has_tensor:
        return mod_segments
    with comfy.model_prefetch.pause_malloc_graph():
        out = []
        changed = False
        for a, b, row in mod_segments:
            if isinstance(row, torch.Tensor):
                n = row.numel()
                if n == 0:
                    changed = True
                    continue
                if n == 1:
                    out.append((a, b, int(row.item())))
                    changed = True
                    continue
                diff = row[1:] != row[:-1]
                nz = torch.nonzero(diff, as_tuple=False).flatten()
                if nz.numel() + 1 <= max_runs:
                    ends = (nz + 1).tolist()
                    starts = [0] + ends
                    ends = ends + [n]
                    vals = row[torch.tensor(starts, device=row.device, dtype=torch.long)].tolist()
                    for s, e, v in zip(starts, ends, vals):
                        out.append((a + s, a + e, int(v)))
                    changed = True
                    continue
            out.append((a, b, row))
        return out if changed else mod_segments


def _mod_chunk(x_chunk, c0, c1, segs, norm, w_f32, scale, shift, dtype, ck_rms_adaln):
    """Apply `norm(x) * (1 + scale) + shift` on `x[c0:c1]`, using fused `ck.rms_adaln` on scalar segments."""
    eps = norm.eps
    for a, b, row in segs:
        if a <= c0 and c1 <= b:
            if isinstance(row, int) and ck_rms_adaln is not None and x_chunk.is_cuda:
                sc = (w_f32 * (1.0 + scale[row].float()) - 1.0).to(dtype)
                sh = shift[row].to(dtype)
                return ck_rms_adaln(x_chunk, sc, sh, eps=eps)
            rsub = row if isinstance(row, int) else row[c0 - a:c1 - a]
            return norm(x_chunk).mul_(1.0 + scale[rsub].to(dtype)).add_(shift[rsub].to(dtype))
    out = torch.empty_like(x_chunk)
    for a, b, row in segs:
        lo, hi = max(a, c0), min(b, c1)
        if lo >= hi:
            continue
        sl = x_chunk[lo - c0:hi - c0]
        if isinstance(row, int) and ck_rms_adaln is not None and x_chunk.is_cuda:
            sc = (w_f32 * (1.0 + scale[row].float()) - 1.0).to(dtype)
            sh = shift[row].to(dtype)
            out[lo - c0:hi - c0] = ck_rms_adaln(sl, sc, sh, eps=eps)
        else:
            rsub = row if isinstance(row, int) else row[lo - a:hi - a]
            out[lo - c0:hi - c0] = norm(sl).mul_(1.0 + scale[rsub].to(dtype)).add_(shift[rsub].to(dtype))
    return out


def _project_and_add_residual(x, proj_in, linear, segs, gate, chunk_size, input_act=None):
    """Compute `x += linear(input_act(proj_in)) * gate` in chunks, fusing residual addcmul into INT8 GEMMs."""
    dtype = x.dtype
    for a, b, row in segs:
        if isinstance(row, int):
            gt = gate[row].to(dtype)
            for c0 in range(a, b, chunk_size):
                c1 = min(c0 + chunk_size, b)
                res = comfy.ops.linear_input_act(linear, proj_in[c0:c1], input_act, residual=x[c0:c1], residual_scale=gt)
                if res.data_ptr() != x[c0:c1].data_ptr():
                    x[c0:c1].copy_(res)
        else:
            for c0 in range(a, b, chunk_size):
                c1 = min(c0 + chunk_size, b)
                out = comfy.ops.linear_input_act(linear, proj_in[c0:c1], input_act)
                x[c0:c1].addcmul_(out, gate[row[c0 - a:c1 - a]].to(dtype))


def _dense_int8_attention(device=None):
    """ComfyUI's INT8 attention, or None when it can't run on `device` (the model's load device): the kernel is
    CUDA or ROCm only, the same check ComfyUI makes before using it for a model."""
    if not comfy.ldm.modules.attention.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE:
        return None
    if device is not None:
        if getattr(device, "type", None) != "cuda":  # ROCm devices are "cuda" too
            return None
        ck = _kitchen()
        check = getattr(ck, "int8_attention_is_available", None) if ck is not None else None
        if check is not None:
            try:
                if not check(device):
                    return None
            except TypeError:  # an older comfy_kitchen without the device argument
                pass
    return comfy.ldm.modules.attention.get_attention_function("comfy_kitchen_int8", None)


def _sigma_start_for_schedule(model, sigmas, start_percent=DENSE_STEP_FRACTION):
    if sigmas is not None and len(sigmas) >= 2:
        n_steps = len(sigmas) - 1
        first_sigma = float(sigmas[0])
        if first_sigma < 0.96:
            return 1.0  # refine / hi-res pass: global structure already set, sparse on every step
        dense_steps = max(1, round(n_steps * start_percent))
        if dense_steps >= n_steps:
            return 0.0
        return float(sigmas[dense_steps]) + 1e-4
    model_sampling = model.get_model_object("model_sampling")
    return float(model_sampling.percent_to_sigma(start_percent))


def _new_sparse_patch(sigma_start, tau=SOL_TAU, extra_tokens=SOL_EXTRA_TOKENS, warn=True):
    """`(patch, h3_eligible, producer_chunk)` from ComfyUI's sparse attention module, or None when this ComfyUI can't
    build a Sol-Attn patch (with `warn`, logged as a warning, since `auto` then runs as `dense int8`). Arguments
    ComfyUI added later are passed only when its constructor takes them: `spark_attn` (Dec 2026) selects the
    Spark-Attn method instead, so it is off here.
    """
    try:
        from comfy_extras.nodes_sparse_attention import PRODUCER_CHUNK, SparseAttnPatch, h3_eligible
        if not hasattr(SparseAttnPatch, "sol_attn_chunked"):  # added in ComfyUI v0.47
            raise AttributeError("this ComfyUI's SparseAttnPatch has no sol_attn_chunked")
        kwargs = dict(tau=tau, topk_ratio=0.0, vsa=False, sigma_start=sigma_start, sigma_end=0.0,
                      min_tokens=MIN_SPARSE_TOKENS, dense_blocks=set(), sink_conditioning="exact_kv_and_rows",
                      extra_tokens=extra_tokens, verbose=False)
        if "spark_attn" in inspect.signature(SparseAttnPatch).parameters:
            kwargs["spark_attn"] = False
        return SparseAttnPatch(**kwargs), h3_eligible, PRODUCER_CHUNK
    except Exception as e:
        if warn:
            logging.warning("MiniMax H3 Pro: sparse attention unavailable (%s: %s); speed=auto runs as dense int8",
                            type(e).__name__, e)
        return None


def _sol_sinks(sparse_patch, opts, n_tokens, block_size=64):
    """Return `(sink_blocks, sink_q)` for `sol_attn_chunked`.

    Stock `SparseAttnPatch.sinks()` marks `[0, video[0])` as exact KV sinks. That works well for T2V/I2V and
    still-image references (3-15% of tokens), but when a full driving/reference video is packed before the target
    video (e.g., Viggle Remake / `ref2va`, where `video[0]` is >50% of all tokens), sinking the entire driving video
    forces every query block to run >50% dense and makes Sol-Attn slower than dense INT8. `sol_attn_chunked` takes a
    single contiguous sink range, so in that case we keep only the compact trailing conditioning segments immediately
    before `video` (reference pictures + target audio) exact so Sol-Attn can sparsify both the driving video and
    target video cleanly. Reordering the prefix to pack `text` into the exact sinks was measured on Remake swap/edit
    and both slowed sampling and loosened motion sync against `dense int8` without visibly improving prompt details.
    """
    sink, sink_q = sparse_patch.sinks(opts, n_tokens)
    if sink[1] <= sink[0]:
        return sink, sink_q
    if (sink[1] - sink[0]) * block_size <= n_tokens * 0.30:
        return sink, sink_q
    layout = opts.get("minimax_h3_layout")
    if layout is None or layout.seq_len != n_tokens:
        return sink, sink_q
    video = next(((a, b) for a, b, kind in layout.segments if kind == "video"), None)
    if video is None or video[0] <= 0:
        return sink, sink_q
    lo = video[0]
    for a, b, _kind in reversed(layout.segments):
        if b > video[0]:
            continue
        if b - a <= 4096:
            lo = a
        else:
            break
    if lo < video[0]:
        blocks = (lo // block_size, (video[0] + block_size - 1) // block_size)
    else:
        text = next(((a, b) for a, b, kind in layout.segments if kind == "text" and b - a <= 4096), None)
        blocks = (text[0] // block_size, (text[1] + block_size - 1) // block_size) if text is not None else (0, 0)
    audio = next(((a, b) for a, b, kind in layout.segments if kind == "audio"), None)
    if audio is not None:
        sq = (audio[0] // block_size, (audio[1] + block_size - 1) // block_size)
    else:
        sq = blocks
    return blocks, sq


def apply_h3_acceleration(model, mode="auto", sigmas=None, tau=SOL_TAU, extra_tokens=SOL_EXTRA_TOKENS,
                          chunk_size=CHUNK_SIZE, enable_sparse=True):
    """Return a cloned model patched for fast MiniMax H3 inference.

    Idempotent: any earlier H3 Pro acceleration patch on `model` is cleanly replaced (or removed when
    `mode == "off (stock)"`), preserving other upstream `dit` patches.
    """
    base_model, _ = strip_h3_acceleration(model)
    if mode == "off (stock)":
        return base_model
    dm = _h3_diffusion_model(base_model)
    if dm is None:
        return base_model

    m = base_model.clone()
    ck = _kitchen()
    ck_rms_adaln = getattr(ck, "rms_adaln", None) if ck is not None else None
    t_opts = m.model_options.get("transformer_options", {})
    has_user_attn = _has_external_attn_override(t_opts)

    # Dense INT8 attention when no custom attention backend was set upstream
    if not has_user_attn:
        int8_fn = _dense_int8_attention(getattr(base_model, "load_device", None))
        if int8_fn is not None:
            m.set_model_optimized_attention(int8_fn)
            override = m.model_options.get("transformer_options", {}).get("optimized_attention_override")
            if override is not None:
                override._h3pro_int8_attn = True

    # Adaptive block-sparse attention (Sol-Attn) in `auto` mode on long video sequences
    sparse_patch = None
    h3_eligible_fn = None
    producer_chunk = 4096
    effective_sparse = bool(enable_sparse) and not _is_image_model(m)
    use_sparse = (
        mode == "auto"
        and effective_sparse
        and not has_user_attn
        and ck is not None
        and hasattr(ck, "sol_attn_chunked")
        and hasattr(ck, "sol_attn_is_available")
        and ck.sol_attn_is_available(getattr(base_model, "load_device", None))
    )
    initial_sigma_start = None
    if use_sparse:
        initial_sigma_start = _sigma_start_for_schedule(m, sigmas)
        parts = _new_sparse_patch(initial_sigma_start, tau, extra_tokens)
        if parts is not None:
            sparse_patch, h3_eligible_fn, producer_chunk = parts

    step_cache = {}

    def _cleanup(_mp):
        step_cache.clear()
        if sparse_patch is not None:
            sparse_patch.reset()
            sparse_patch.sigma_start = initial_sigma_start

    m.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_CLEANUP, ACCEL_KEY, _cleanup)

    if sparse_patch is not None:
        def _prepare_sample(executor, guider, run_sigmas, extra_args, *args, **kwargs):
            sparse_patch.reset()
            sparse_patch.sigma_start = _sigma_start_for_schedule(getattr(guider, "model_patcher", m), run_sigmas)
            return executor(guider, run_sigmas, extra_args, *args, **kwargs)

        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, ACCEL_KEY, _prepare_sample)

    accel_info = {
        "mode": mode,
        "enable_sparse": effective_sparse,
        "tau": tau,
        "extra_tokens": extra_tokens,
        "chunk_size": chunk_size,
    }
    blocks_replace = m.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})

    def make_block_patch(block, idx, prev):
        def fast_block_wrap(args_in):
            x = args_in["img"]
            t_emb = args_in["t_emb"]
            segs = args_in["mod_segments"]
            rope_freqs = args_in["rope_freqs"]
            opts = args_in["transformer_options"]
            dtype = x.dtype
            n_tokens = x.shape[0]

            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)
            w1_f32 = mm.cast_to(block.norm1.weight, device=x.device).float() if (ck_rms_adaln is not None and x.is_cuda) else None

            use_sparse_now = (
                sparse_patch is not None
                and args_in.get("attention") is None
                and not _has_external_attn_override(opts)
                and h3_eligible_fn(block.attn, x, rope_freqs, opts, sparse_patch, idx)
            )

            if use_sparse_now:
                attn = block.attn
                heads, head_dim = attn.heads, attn.head_dim
                qw = mm.cast_to(attn.q_norm.weight, device=x.device)
                kw = mm.cast_to(attn.k_norm.weight, device=x.device)
                sink, sink_q = _sol_sinks(sparse_patch, opts, n_tokens)
                skey = (idx, n_tokens, tuple(opts.get("uuids", ())))

                def chunks():
                    for i in range(0, n_tokens, producer_chunk):
                        j = min(i + producer_chunk, n_tokens)
                        hc = _mod_chunk(x[i:j], i, j, segs, block.norm1, w1_f32, scale_msa, shift_msa, dtype, ck_rms_adaln)
                        yield attn.qkv_proj(hc)

                out = sparse_patch.sol_attn_chunked(
                    skey, chunks, n_tokens, heads, rope_freqs, (qw, kw),
                    sink_blocks=list(sink), sink_q=list(sink_q), rope_eps=attn.q_norm.eps,
                )
                out = out.view(n_tokens, heads * head_dim)
                _project_and_add_residual(x, out, attn.out_proj, segs, gate_msa, chunk_size)
                del out
            else:
                h = _mod_chunk(x, 0, n_tokens, segs, block.norm1, w1_f32, scale_msa, shift_msa, dtype, ck_rms_adaln)
                attn_fn = args_in.get("attention") or block.attn
                attn_out = attn_fn(h, rope_freqs=rope_freqs, transformer_options=opts)
                del h
                for a, b, row in segs:
                    x[a:b].addcmul_(attn_out[a:b], gate_msa[row].to(dtype))
                del attn_out

            # Chunked MLP: fused rms_adaln + fc1 + fused swiglu+fc2+residual epilogue
            w2_f32 = mm.cast_to(block.norm2.weight, device=x.device).float() if (ck_rms_adaln is not None and x.is_cuda) else None
            eps2 = block.norm2.eps
            fc1, fc2 = block.mlp.fc1, block.mlp.fc2
            for a, b, row in segs:
                if isinstance(row, int):
                    use_fused = ck_rms_adaln is not None and x.is_cuda
                    sc = (w2_f32 * (1.0 + scale_mlp[row].float()) - 1.0).to(dtype) if use_fused else None
                    sc_raw = None if use_fused else (1.0 + scale_mlp[row].to(dtype))
                    sh = shift_mlp[row].to(dtype)
                    gt = gate_mlp[row].to(dtype)
                    for c0 in range(a, b, chunk_size):
                        c1 = min(c0 + chunk_size, b)
                        if use_fused:
                            hc = ck_rms_adaln(x[c0:c1], sc, sh, eps=eps2)
                        else:
                            hc = block.norm2(x[c0:c1]).mul_(sc_raw).add_(sh)
                        f1 = fc1(hc)
                        del hc
                        res = comfy.ops.linear_input_act(fc2, f1, "swiglu", residual=x[c0:c1], residual_scale=gt)
                        del f1
                        if res.data_ptr() != x[c0:c1].data_ptr():
                            x[c0:c1].copy_(res)
                else:
                    for c0 in range(a, b, chunk_size):
                        c1 = min(c0 + chunk_size, b)
                        rsub = row[c0 - a:c1 - a]
                        hc = block.norm2(x[c0:c1]).mul_(1.0 + scale_mlp[rsub].to(dtype)).add_(shift_mlp[rsub].to(dtype))
                        mc = comfy.ops.linear_input_act(fc2, fc1(hc), "swiglu")
                        del hc
                        x[c0:c1].addcmul_(mc, gate_mlp[rsub].to(dtype))
                        del mc
            return {"img": x}

        def block_patch(b_args, extra):
            mods = b_args["mod_segments"]
            key = id(mods)
            if idx == 0 or step_cache.get("key") != key:
                rle = _rle_mod_segments(mods)
                step_cache["key"] = key
                step_cache["mods"] = rle
            else:
                rle = step_cache["mods"]
            if rle is not mods:
                b_args = {**b_args, "mod_segments": rle}
            if prev is None:
                return fast_block_wrap(b_args)
            return prev(b_args, {**extra, "original_block": fast_block_wrap})

        block_patch._h3pro_accel_prev = prev
        block_patch._h3pro_accel_info = accel_info
        return block_patch

    for i, block in enumerate(dm.blocks):
        prev = blocks_replace.get(("double_block", i))
        m.set_model_patch_replace(make_block_patch(block, i, prev), "dit", "double_block", i)
    return m


def describe_acceleration(model, mode="auto", enable_sparse=True):
    if mode == "off (stock)":
        return ""
    ck = _kitchen()
    t_opts = model.model_options.get("transformer_options", {})
    if _has_external_attn_override(t_opts):
        return ", fast blocks (upstream attention kept)"
    effective_sparse = bool(enable_sparse) and not _is_image_model(model)
    has_int8 = _dense_int8_attention(getattr(model, "load_device", None)) is not None
    has_sol = (
        mode == "auto"
        and effective_sparse
        and ck is not None
        and hasattr(ck, "sol_attn_chunked")
        and hasattr(ck, "sol_attn_is_available")
        and ck.sol_attn_is_available(getattr(model, "load_device", None))
        and _new_sparse_patch(1.0, warn=False) is not None
    )
    if has_sol and has_int8:
        return ", fast (INT8 + Sol-Attn)"
    if has_sol:
        return ", fast (Sol-Attn)"
    if has_int8:
        return ", fast (INT8)"
    return ", fast blocks"


def _node_summary(base_model, mode, prev_info=None):
    if mode == "off (stock)":
        return "off (stock): removed upstream Fast Sampling" if prev_info else "off (stock): model left untouched"
    if _h3_diffusion_model(base_model) is None:
        return "not a MiniMax H3 model; left untouched"
    is_img = _is_image_model(base_model)
    desc = describe_acceleration(base_model, mode, enable_sparse=not is_img).lstrip(", ")
    line = "%s (H3-Image): %s" % (mode, desc) if is_img else "%s: %s" % (mode, desc)
    t_opts = base_model.model_options.get("transformer_options", {})
    device = getattr(getattr(base_model, "load_device", None), "type", None)
    both = mode == "auto" and not is_img  # Sol-Attn applies only to auto on H3 video
    kernels = "INT8 attention and Sol-Attn" if both else "INT8 attention"
    if device not in (None, "cuda") and not _has_external_attn_override(t_opts) and desc == "fast blocks":
        return line + ("\n- %s %s an NVIDIA GPU (CUDA) or an AMD GPU with ROCm; on %s only the fast blocks run, a "
                       "smaller speedup that hasn't been measured there" % (kernels, "need" if both else "needs", device))
    if device == "cuda" and not _has_external_attn_override(t_opts) and desc == "fast blocks":
        return line + ("\n- %s can't run on this GPU: %s an NVIDIA GTX 16 or RTX 20-series or newer, or an AMD Radeon "
                       "RX 7000-series or newer under ROCm, and ComfyUI's comfy_kitchen package; only the fast blocks "
                       "run" % (kernels, "they need" if both else "it needs"))
    if mode == "auto" and not is_img and not _has_external_attn_override(t_opts) and "Sol-Attn" not in desc:
        line += ("\n- Sol-Attn unavailable on this setup; running dense INT8" if "INT8" in desc
                 else "\n- Sol-Attn unavailable on this setup")
    return line


class H3ProFastSampling(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProFastSampling",
            display_name="Fast Sampling (H3 Pro)",
            category=CATEGORY,
            search_aliases=["minimax h3 pro", "accelerate", "speed", "fast", "int8", "sparse", "sol-attn", "vram", "optimize"],
            description="Speeds up MiniMax H3 sampling roughly 2-5x on NVIDIA and AMD ROCm GPUs and cuts peak VRAM "
                        "spikes on hi-res passes. "
                        "Place it anywhere along a MiniMax H3 model wire. Works with ComfyUI's stock nodes, Sampling "
                        "Preset, KSampler, Remake Chunked Sampler, and H3-Image, and one node right after UNETLoader "
                        "covers both pass 1 and pass 2.",
            inputs=[
                io.Model.Input("model", tooltip="A MiniMax H3 video or H3-Image model (from UNETLoader, a LoRA loader, "
                                                "or ModelSamplingMiniMaxH3)."),
                io.Combo.Input("speed", options=MODES, default=MODES[0],
                               tooltip="auto: fastest (roughly 2-5x faster on video on NVIDIA and AMD ROCm GPUs, "
                                       "lower peak VRAM on hi-res passes). "
                                       "Uses full INT8 attention on early steps, then sparse attention (Sol-Attn) while "
                                       "keeping your prompt, references, and audio full (on Remake and other runs with a "
                                       "reference video, only the pictures and audio stay full). On hi-res/refine passes, "
                                       "runs sparse on every step. On H3-Image, uses dense INT8 and fast blocks. "
                                       "dense int8: full INT8 attention on every step with the same VRAM savings, for "
                                       "shots where auto softens detail or hi-res passes closer to stock. "
                                       "off (stock): leaves ComfyUI's stock H3 model untouched (or removes an upstream "
                                       "Fast Sampling patch) for A/B tests or troubleshooting."),
            ],
            outputs=[io.Model.Output(tooltip="The accelerated model, for Sampling Preset, BasicGuider, KSampler, or Viggle.")],
        )

    @classmethod
    def execute(cls, model, speed="auto") -> io.NodeOutput:
        base_model, prev_info = strip_h3_acceleration(model)
        summary = _node_summary(base_model, speed, prev_info=prev_info)
        out = apply_h3_acceleration(base_model, mode=speed)
        return io.NodeOutput(out, ui=ui.PreviewText(summary))


NODES = [H3ProFastSampling]
