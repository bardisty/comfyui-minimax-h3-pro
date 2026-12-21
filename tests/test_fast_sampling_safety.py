import contextlib
import copy
import sys
import types

import pytest
import torch

from minimax_h3_pro import accelerate, race, refgen


class _FakeCastOp:
    comfy_cast_weights = True
    comfy_force_forward = False
    weight_function = []
    bias_function = []


class _OffloadedLinear(torch.nn.Module, _FakeCastOp):
    """Linear whose parameter lives on `meta` (offloaded) and whose bytes are staged by CastBiasWeightContext."""

    def __init__(self, weight, bias=None, vbar=False, prefetched=False):
        super().__init__()
        self.in_features = weight.shape[1]
        self.out_features = weight.shape[0]
        self._host_weight = weight.detach().clone().contiguous()
        self._host_bias = bias.detach().clone().contiguous() if bias is not None else None
        self.weight = torch.nn.Parameter(
            torch.empty(weight.shape, dtype=weight.dtype, device="meta"), requires_grad=False
        )
        self.bias = (
            torch.nn.Parameter(torch.empty(bias.shape, dtype=bias.dtype, device="meta"), requires_grad=False)
            if bias is not None
            else None
        )
        if vbar:
            self._v = ("vbar", id(self), self._host_weight.nbytes)
        if prefetched:
            self._prefetch = {"signature": "sig", "resident": True}

    def forward(self, inp):
        with accelerate.comfy.ops.CastBiasWeightContext(
            self, inp, dtype=inp.dtype, device=inp.device, offloadable=True
        ) as (w, b):
            return torch.nn.functional.linear(inp, w, b)


class _OffloadedRMSNorm(torch.nn.Module, _FakeCastOp):
    """RMSNorm stand-in that casts its weight via CastBiasWeightContext (e.g. --novram or >16 KB VBAR)."""

    def __init__(self, weight, eps=1e-6, vbar=False, prefetched=False, resident=False):
        super().__init__()
        self._host_weight = weight.detach().clone().contiguous()
        if resident:
            self.weight = torch.nn.Parameter(self._host_weight.clone(), requires_grad=False)
        else:
            self.weight = torch.nn.Parameter(
                torch.empty(weight.shape, dtype=weight.dtype, device="meta"), requires_grad=False
            )
        self.bias = None
        self.eps = eps
        self.normalized_shape = tuple(weight.shape)
        self.weight_function = []
        self.bias_function = []
        if vbar:
            self._v = ("vbar", id(self), self._host_weight.nbytes)
        if prefetched:
            self._prefetch = {"signature": "sig", "resident": True}

    def forward(self, inp):
        with accelerate.comfy.ops.CastBiasWeightContext(
            self, inp, dtype=inp.dtype, device=inp.device, offloadable=True
        ) as (w, _b):
            return torch.nn.functional.rms_norm(inp, self.normalized_shape, w, self.eps)


class _SharedStreamCastHarness:
    """Stand-in for ComfyUI's CastBiasWeightContext with per-stream shared cast buffers.

    Models `comfy/ops.py`:
    - `NUM_STREAMS == 0`: no offload stream, fresh tensor per cast.
    - VBAR (`_v`) with `_prefetch`: pre-sliced into disjoint offsets in one batch, never rewrites offset 0.
    - VBAR (`_v`) without `_prefetch`: always starts `cast_buffer_offset = 0` on the stream buffer, ignoring `cuda_malloc`.
    - Non-VBAR with `cuda_malloc=True`: fresh tensor per cast.
    - Non-VBAR with `cuda_malloc=False`: reuses `buffers[stream_idx % num_streams]` from offset 0.
    """

    def __init__(self, num_streams, cuda_malloc, buf_bytes=65536):
        self.num_streams = num_streams
        self.cuda_malloc = cuda_malloc
        self.buf_bytes = buf_bytes
        self.buffers_by_device = {}
        self.buffers = self._buffers_for(torch.device("cpu"))
        self.cursor = 0
        self.active = 0
        self.max_concurrent = 0
        self.cast_counts = {}

    def _buffers_for(self, device):
        key = str(device)
        bufs = self.buffers_by_device.get(key)
        if bufs is None:
            bufs = [torch.zeros(self.buf_bytes, dtype=torch.uint8, device=device) for _ in range(max(self.num_streams, 0))]
            self.buffers_by_device[key] = bufs
        return bufs

    def _stage_into(self, buf, host_w, host_b):
        w_nbytes = host_w.numel() * host_w.element_size()
        w_view = buf[:w_nbytes].view(host_w.dtype).view(host_w.shape)
        w_view.copy_(host_w)
        b_view = None
        if host_b is not None:
            b_nbytes = host_b.numel() * host_b.element_size()
            b_view = buf[w_nbytes:w_nbytes + b_nbytes].view(host_b.dtype).view(host_b.shape)
            b_view.copy_(host_b)
        return w_view, b_view

    def make_context_cls(self):
        harness = self

        class _Ctx:
            def __init__(self, module, input=None, dtype=None, device=None, **_kw):
                self.module = module
                harness.cast_counts[module] = harness.cast_counts.get(module, 0) + 1
                target_dev = device if device is not None else (input.device if input is not None else torch.device("cpu"))
                target_dtype = dtype if dtype is not None else (input.dtype if input is not None else None)
                host_w = getattr(module, "_host_weight", module.weight)
                host_b = getattr(module, "_host_bias", getattr(module, "bias", None))

                if module.weight.device == target_dev and (module.bias is None or module.bias.device == target_dev):
                    w, b = module.weight, module.bias
                    if getattr(module, "weight_function", None) or getattr(module, "weight_lowvram_function", None):
                        w = w.clone()
                elif harness.num_streams == 0:
                    w = host_w.to(device=target_dev, copy=True)
                    b = host_b.to(device=target_dev, copy=True) if host_b is not None else None
                elif hasattr(module, "_v") and getattr(module, "_prefetch", None) is not None:
                    # Prefetched VBAR batch gave each module its own disjoint buffer slice.
                    w = host_w.to(device=target_dev, copy=True)
                    b = host_b.to(device=target_dev, copy=True) if host_b is not None else None
                elif not hasattr(module, "_v") and harness.cuda_malloc:
                    w = host_w.to(device=target_dev, copy=True)
                    b = host_b.to(device=target_dev, copy=True) if host_b is not None else None
                else:
                    bufs = harness._buffers_for(target_dev)
                    buf = bufs[harness.cursor % harness.num_streams]
                    harness.cursor += 1
                    w, b = harness._stage_into(buf, host_w, host_b)

                if target_dtype is not None and w.dtype != target_dtype:
                    w = w.to(dtype=target_dtype)
                lowvram_fn = getattr(module, "weight_lowvram_function", None)
                if lowvram_fn is not None:
                    w = lowvram_fn(w)
                for fn in getattr(module, "weight_function", ()):
                    w = fn(w)
                if b is not None:
                    if target_dtype is not None and b.dtype != target_dtype:
                        b = b.to(dtype=target_dtype)
                    for fn in getattr(module, "bias_function", ()):
                        b = fn(b)
                self.pair = (w, b)

            def __enter__(self):
                harness.active += 1
                harness.max_concurrent = max(harness.max_concurrent, harness.active)
                return self.pair

            def __exit__(self, *_args):
                harness.active -= 1

        return _Ctx


def _install_cast_harness(monkeypatch, num_streams, cuda_malloc):
    harness = _SharedStreamCastHarness(num_streams=num_streams, cuda_malloc=cuda_malloc)
    ctx_cls = harness.make_context_cls()

    def eager_act(inp, act):
        if act == "swiglu":
            g, u = inp.chunk(2, dim=-1)
            return torch.nn.functional.silu(g) * u
        return inp

    def linear_input_act(linear, inp, act=None, residual=None, residual_scale=None):
        inp = eager_act(inp, act)
        out = linear(inp)
        if residual is not None:
            residual.addcmul_(out, residual_scale)
            return residual
        return out

    def linear_input_act_(inp, w, b, act=None, residual=None, residual_scale=None):
        inp = eager_act(inp, act)
        out = torch.nn.functional.linear(inp, w, b)
        if residual is not None:
            residual.addcmul_(out, residual_scale)
            return residual
        return out

    monkeypatch.setattr(accelerate.mm, "NUM_STREAMS", num_streams, raising=False)
    monkeypatch.setattr(accelerate.mm, "in_training", False, raising=False)
    monkeypatch.setattr(
        accelerate.comfy,
        "cli_args",
        types.SimpleNamespace(args=types.SimpleNamespace(cuda_malloc=cuda_malloc)),
        raising=False,
    )
    monkeypatch.setattr(accelerate.comfy.ops, "CastWeightBiasOp", _FakeCastOp, raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "MixedPrecisionOp", type("_NoMixed", (), {}), raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "QuantizedTensor", type("_NoQuant", (), {}), raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "CastBiasWeightContext", ctx_cls, raising=False)
    monkeypatch.setattr(
        accelerate.comfy.ops,
        "disable_weight_init",
        types.SimpleNamespace(Linear=_OffloadedLinear),
        raising=False,
    )
    monkeypatch.setattr(
        accelerate.comfy.ops,
        "manual_cast",
        types.SimpleNamespace(Linear=_OffloadedLinear),
        raising=False,
    )
    monkeypatch.setattr(accelerate.comfy.ops, "run_every_op", lambda: None, raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "_fp16_linear_wanted", lambda _x: False, raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "_eager_input_act", eager_act, raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "linear_input_act", linear_input_act, raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "linear_input_act_", linear_input_act_, raising=False)
    return harness


def test_shared_buffer_harness_overwrites_held_weight_on_single_stream(monkeypatch):
    """Sanity check: the stand-in actually corrupts a held weight when two casts overlap on 1 stream."""
    _install_cast_harness(monkeypatch, num_streams=1, cuda_malloc=False)
    lin1 = _OffloadedLinear(torch.full((4, 4), 1.0))
    lin2 = _OffloadedLinear(torch.full((4, 4), 7.0))
    with accelerate.comfy.ops.CastBiasWeightContext(lin1, device=torch.device("cpu")) as (w1, _):
        assert torch.all(w1 == 1.0)
        with accelerate.comfy.ops.CastBiasWeightContext(lin2, device=torch.device("cpu")) as (w2, _):
            assert torch.all(w2 == 7.0)
        # w1 backed by the single stream's buffer was overwritten by lin2's cast
        assert torch.all(w1 == 7.0)


def test_can_nest_two_casts_matrix(monkeypatch):
    dev = torch.device("cuda:0")
    off_w = torch.empty((4, 4), device="meta")
    on_dev_w = torch.empty((4, 4), device="cpu")
    cpu_dev = torch.device("cpu")

    def make_lin(weight, bias=None, vbar=False, prefetched=False):
        ns = types.SimpleNamespace(weight=weight, bias=bias)
        if vbar:
            ns._v = ("vbar", 0, 64)
        if prefetched:
            ns._prefetch = {"signature": "sig"}
        return ns

    def set_env(num_streams, cuda_malloc):
        monkeypatch.setattr(accelerate.mm, "NUM_STREAMS", num_streams, raising=False)
        monkeypatch.setattr(
            accelerate.comfy,
            "cli_args",
            types.SimpleNamespace(args=types.SimpleNamespace(cuda_malloc=cuda_malloc)),
            raising=False,
        )

    # Offloaded non-VBAR
    set_env(num_streams=1, cuda_malloc=False)
    assert not accelerate._can_nest_two_casts(make_lin(off_w), dev)
    set_env(num_streams=1, cuda_malloc=True)
    assert accelerate._can_nest_two_casts(make_lin(off_w), dev)
    set_env(num_streams=0, cuda_malloc=False)
    assert accelerate._can_nest_two_casts(make_lin(off_w), dev)
    set_env(num_streams=2, cuda_malloc=False)
    assert accelerate._can_nest_two_casts(make_lin(off_w), dev)

    # Resident weights (and offloaded bias)
    set_env(num_streams=1, cuda_malloc=False)
    assert accelerate._can_nest_two_casts(make_lin(on_dev_w), cpu_dev)
    assert accelerate._can_nest_two_casts(make_lin(on_dev_w, bias=torch.empty(4, device="cpu")), cpu_dev)
    assert not accelerate._can_nest_two_casts(make_lin(on_dev_w, bias=torch.empty(4, device="meta")), cpu_dev)

    # VBAR without _prefetch: overlaps on 1 stream even when cuda_malloc=True, safe on 0 or >=2 streams
    set_env(num_streams=1, cuda_malloc=False)
    assert not accelerate._can_nest_two_casts(make_lin(off_w, vbar=True, prefetched=False), dev)
    set_env(num_streams=1, cuda_malloc=True)
    assert not accelerate._can_nest_two_casts(make_lin(off_w, vbar=True, prefetched=False), dev)
    set_env(num_streams=0, cuda_malloc=False)
    assert accelerate._can_nest_two_casts(make_lin(off_w, vbar=True, prefetched=False), dev)
    set_env(num_streams=2, cuda_malloc=False)
    assert accelerate._can_nest_two_casts(make_lin(off_w, vbar=True, prefetched=False), dev)

    # VBAR with _prefetch: cast in one batch at increasing offsets -> safe on 1 stream only if both are prefetched
    set_env(num_streams=1, cuda_malloc=False)
    pref_a = make_lin(off_w, vbar=True, prefetched=True)
    pref_b = make_lin(off_w, vbar=True, prefetched=True)
    unpref_b = make_lin(off_w, vbar=True, prefetched=False)
    assert accelerate._can_nest_two_casts(pref_a, dev, pref_b)
    assert not accelerate._can_nest_two_casts(pref_a, dev, unpref_b)


def _setup_minimal_accel_model(monkeypatch, block):
    class _FakeH3Model:
        audio_latents_dim = 32

        def __init__(self, blk):
            self.blocks = [blk]

    class _FakeH3Image(_FakeH3Model):
        audio_latents_dim = None

    mod = types.ModuleType("comfy.ldm.minimax.model")
    mod.MiniMaxH3Model = _FakeH3Model
    mod.MiniMaxH3ImageModel = _FakeH3Image
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax", types.ModuleType("comfy.ldm.minimax"))
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax.model", mod)
    monkeypatch.setattr(accelerate.comfy.patcher_extension, "CallbacksMP", types.SimpleNamespace(ON_CLEANUP="on_cleanup"))
    monkeypatch.setattr(accelerate.comfy.patcher_extension, "WrappersMP", types.SimpleNamespace(SAMPLER_SAMPLE="sampler_sample"))
    monkeypatch.setattr(accelerate, "_kitchen", lambda: None)
    monkeypatch.setattr(accelerate, "_dense_int8_attention", lambda device=None: None)

    class _Patcher:
        def __init__(self, dm):
            self._dm = dm
            self.load_device = torch.device("cpu")
            self.model_options = {"transformer_options": {}}
            self.callbacks = {}
            self.wrappers = {}

        def get_model_object(self, name):
            if name == "diffusion_model":
                return self._dm
            if name == "model_sampling":
                return types.SimpleNamespace(percent_to_sigma=lambda p: 1.0 - float(p))
            return None

        def clone(self):
            c = _Patcher(self._dm)
            c.load_device = self.load_device
            c.model_options = {"transformer_options": {}}
            return c

        def set_model_patch_replace(self, patch, name, block_name, number):
            pr = self.model_options["transformer_options"].setdefault("patches_replace", {})
            pr.setdefault(name, {})[(block_name, number)] = patch

        def add_callback_with_key(self, call_type, key, cb):
            self.callbacks.setdefault(call_type, {}).setdefault(key, []).append(cb)

        def remove_callbacks_with_key(self, call_type, key):
            self.callbacks.get(call_type, {}).pop(key, None)

        def add_wrapper_with_key(self, wrapper_type, key, wrapper):
            self.wrappers.setdefault(wrapper_type, {}).setdefault(key, []).append(wrapper)

        def remove_wrappers_with_key(self, wrapper_type, key):
            self.wrappers.get(wrapper_type, {}).pop(key, None)

    return _Patcher(_FakeH3Model(block))


@pytest.mark.parametrize(
    "num_streams,cuda_malloc,vbar,prefetched,expect_hoist",
    [
        (1, False, False, False, False),
        (1, True, True, False, False),
        (1, False, True, True, True),
        (0, False, False, False, True),
        (0, False, True, False, True),
        (2, False, False, False, True),
    ],
)
def test_accelerate_mlp_identical_chunks_no_single_stream_corruption(
    monkeypatch, num_streams, cuda_malloc, vbar, prefetched, expect_hoist
):
    """Site 1 (accelerate.py MLP): identical chunks stay identical under a single-stream shared buffer."""
    harness = _install_cast_harness(monkeypatch, num_streams=num_streams, cuda_malloc=cuda_malloc)
    torch.manual_seed(101)
    dim, hidden = 8, 12
    w_fc1 = torch.randn(hidden * 2, dim)
    w_fc2 = torch.randn(dim, hidden)

    class _FakeBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = torch.nn.RMSNorm(dim)
            self.norm2 = torch.nn.RMSNorm(dim)
            self.attn = lambda h, rope_freqs=None, transformer_options=None: torch.zeros_like(h)
            self.mlp = types.SimpleNamespace(
                fc1=_OffloadedLinear(w_fc1, vbar=vbar, prefetched=prefetched),
                fc2=_OffloadedLinear(w_fc2, vbar=vbar, prefetched=prefetched),
            )
            self.mods = tuple(torch.randn(1, dim) * 0.25 for _ in range(6))

        def adaln_proj(self, _t):
            return self.mods

    blk = _FakeBlock()
    patched = accelerate.apply_h3_acceleration(_setup_minimal_accel_model(monkeypatch, blk), mode="dense int8", chunk_size=4)
    block_patch = patched.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 0)]

    # 3 identical chunks of 4 tokens (12 tokens total, chunk_size=4)
    chunk = torch.randn(4, dim)
    x = chunk.repeat(3, 1)
    shift_mlp, scale_mlp, gate_mlp = blk.mods[3], blk.mods[4], blk.mods[5]

    # Exact reference on one chunk
    h_ref = blk.norm2(chunk) * (1.0 + scale_mlp[0]) + shift_mlp[0]
    g_ref, u_ref = torch.nn.functional.linear(h_ref, w_fc1).chunk(2, dim=-1)
    mlp_ref = torch.nn.functional.linear(torch.nn.functional.silu(g_ref) * u_ref, w_fc2)
    expected_chunk = chunk + mlp_ref * gate_mlp[0]

    out = block_patch(
        {"img": x.clone(), "t_emb": None, "mod_segments": [(0, 12, 0)], "rope_freqs": None, "transformer_options": {}},
        {"original_block": None},
    )["img"]

    assert torch.equal(out[0:4], out[4:8])
    assert torch.equal(out[0:4], out[8:12])
    assert torch.allclose(out[0:4], expected_chunk, atol=1e-6)
    if expect_hoist:
        assert harness.cast_counts[blk.mlp.fc1] == 1
        assert harness.cast_counts[blk.mlp.fc2] == 1
    else:
        assert harness.max_concurrent == 1
        assert harness.cast_counts[blk.mlp.fc1] == 3
        assert harness.cast_counts[blk.mlp.fc2] == 3


def test_accelerate_mlp_two_streams_partial_hoist_does_not_corrupt(monkeypatch):
    """With 2 streams and 3 chunks, if fc2 cannot be hoisted, fc1 must be released so fc2 doesn't wrap onto stream 0."""
    harness = _install_cast_harness(monkeypatch, num_streams=2, cuda_malloc=False)
    torch.manual_seed(202)
    dim, hidden = 8, 12
    w_fc1 = torch.randn(hidden * 2, dim)
    w_fc2 = torch.randn(dim, hidden)

    fc1 = _OffloadedLinear(w_fc1)
    fc2 = _OffloadedLinear(w_fc2)
    # Prevent _cast_linear_once from hoisting fc2 while fc1 remains hoistable.
    fc2.comfy_force_forward = True

    class _FakeBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = torch.nn.RMSNorm(dim)
            self.norm2 = torch.nn.RMSNorm(dim)
            self.attn = lambda h, rope_freqs=None, transformer_options=None: torch.zeros_like(h)
            self.mlp = types.SimpleNamespace(fc1=fc1, fc2=fc2)
            self.mods = tuple(torch.randn(1, dim) * 0.25 for _ in range(6))

        def adaln_proj(self, _t):
            return self.mods

    blk = _FakeBlock()
    patched = accelerate.apply_h3_acceleration(_setup_minimal_accel_model(monkeypatch, blk), mode="dense int8", chunk_size=4)
    block_patch = patched.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 0)]

    chunk = torch.randn(4, dim)
    out = block_patch(
        {"img": chunk.repeat(3, 1), "t_emb": None, "mod_segments": [(0, 12, 0)], "rope_freqs": None, "transformer_options": {}},
        {"original_block": None},
    )["img"]

    assert torch.equal(out[0:4], out[4:8])
    assert torch.equal(out[0:4], out[8:12])
    assert harness.max_concurrent == 1


@pytest.mark.parametrize(
    "num_streams,cuda_malloc,vbar,prefetched,expect_hoist",
    [
        (1, False, False, False, False),
        (1, True, True, False, False),
        (1, False, True, True, True),
        (0, False, False, False, True),
        (2, False, False, False, True),
    ],
)
def test_refgen_block_views_identical_views_no_single_stream_corruption(
    monkeypatch, num_streams, cuda_malloc, vbar, prefetched, expect_hoist
):
    """Sites 2 & 3 (refgen.py qkv_proj/out_proj and fc1/fc2): identical views give identical outputs."""
    harness = _install_cast_harness(monkeypatch, num_streams=num_streams, cuda_malloc=cuda_malloc)
    torch.manual_seed(303)
    heads, head_dim = 2, 4
    dim = heads * head_dim
    hidden = 12

    w_qkv = torch.randn(dim * 3, dim)
    w_out = torch.randn(dim, dim)
    w_fc1 = torch.randn(hidden * 2, dim)
    w_fc2 = torch.randn(dim, hidden)

    class _FakeAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = heads
            self.head_dim = head_dim
            self.qkv_proj = _OffloadedLinear(w_qkv, vbar=vbar, prefetched=prefetched)
            self.out_proj = _OffloadedLinear(w_out, vbar=vbar, prefetched=prefetched)
            self.q_norm = torch.nn.RMSNorm(head_dim)
            self.k_norm = torch.nn.RMSNorm(head_dim)
            self.comfy_attention = None

        def forward(self, h, rope_freqs=None, transformer_options=None):
            raise AssertionError("expected fast dense attention path in _run_h3_image_block_views")

    class _FakeBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = torch.nn.RMSNorm(dim)
            self.norm2 = torch.nn.RMSNorm(dim)
            self.attn = _FakeAttention()
            self.mlp = types.SimpleNamespace(
                fc1=_OffloadedLinear(w_fc1, vbar=vbar, prefetched=prefetched),
                fc2=_OffloadedLinear(w_fc2, vbar=vbar, prefetched=prefetched),
            )
            self.mods = tuple(torch.randn(1, dim) * 0.2 for _ in range(6))

        def adaln_proj(self, _t):
            return self.mods

    class _FakeKitchen:
        def rms_rope_split_half_(self, q, k, rf, qw, kw, epsilon=1e-6, rot_dim=0):
            q.copy_(torch.nn.functional.rms_norm(q, (head_dim,), qw, epsilon))
            k.copy_(torch.nn.functional.rms_norm(k, (head_dim,), kw, epsilon))

    class _Container:
        def __init__(self, t):
            self.t = t

    def fake_opt_attn(qc, kc, vc, _heads, **_kw):
        out = torch.nn.functional.scaled_dot_product_attention(qc.t, kc.t, vc.t)
        return out.transpose(1, 2).reshape(1, -1, dim)

    minimax_mod = types.ModuleType("comfy.ldm.minimax.model")
    minimax_mod.Attention = _FakeAttention
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax", types.ModuleType("comfy.ldm.minimax"))
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax.model", minimax_mod)
    monkeypatch.setattr(accelerate, "_kitchen", lambda: _FakeKitchen())
    monkeypatch.setattr(refgen.comfy.model_management, "cast_to", lambda t, device=None: t)
    monkeypatch.setattr(refgen.comfy.ldm.modules.attention, "AttentionTensorContainer", _Container, raising=False)
    monkeypatch.setattr(refgen.comfy.ldm.modules.attention, "optimized_attention", fake_opt_attn, raising=False)

    blk = _FakeBlock()
    base_x = torch.randn(5, dim)
    rf = torch.zeros(1, 5, head_dim // 2, 1, 2)
    hs = [base_x.clone(), base_x.clone(), base_x.clone()]
    mod_segs = [[(0, 5, 0)]] * 3
    view_opts = [{}, {}, {}]

    with torch.no_grad():
        # Ground-truth reference for one view
        s1, sc1, g1, s2, sc2, g2 = blk.mods
        h1 = blk.norm1(base_x) * (1.0 + sc1[0]) + s1[0]
        q, k, v = torch.nn.functional.linear(h1, w_qkv).split(dim, dim=-1)
        q = torch.nn.functional.rms_norm(q.view(1, 5, heads, head_dim), (head_dim,), blk.attn.q_norm.weight, blk.attn.q_norm.eps)[0]
        k = torch.nn.functional.rms_norm(k.view(1, 5, heads, head_dim), (head_dim,), blk.attn.k_norm.weight, blk.attn.k_norm.eps)[0]
        v = v.view(5, heads, head_dim)
        ao = fake_opt_attn(_Container(q.transpose(0, 1).unsqueeze(0)), _Container(k.transpose(0, 1).unsqueeze(0)),
                           _Container(v.transpose(0, 1).unsqueeze(0)), heads).squeeze(0)
        x_ref = base_x + torch.nn.functional.linear(ao, w_out) * g1[0]
        h2 = blk.norm2(x_ref) * (1.0 + sc2[0]) + s2[0]
        fg, fu = torch.nn.functional.linear(h2, w_fc1).chunk(2, dim=-1)
        x_ref = x_ref + torch.nn.functional.linear(torch.nn.functional.silu(fg) * fu, w_fc2) * g2[0]

        refgen._run_h3_image_block_views(blk, hs, None, mod_segs, [rf, rf, rf], view_opts, 0)

    assert torch.equal(hs[0], hs[1])
    assert torch.equal(hs[0], hs[2])
    assert torch.allclose(hs[0], x_ref, atol=1e-6)
    all_linears = (blk.attn.qkv_proj, blk.attn.out_proj, blk.mlp.fc1, blk.mlp.fc2)
    if expect_hoist:
        assert all(harness.cast_counts[m] == 1 for m in all_linears)
    else:
        assert harness.max_concurrent == 1
        assert all(harness.cast_counts[m] == 3 for m in all_linears)


def test_refgen_block_views_offloaded_norms_two_streams_no_corruption(monkeypatch):
    """When block.norm1/norm2 are themselves offloaded (--novram --disable-cuda-malloc), linears are not clobbered."""
    harness = _install_cast_harness(monkeypatch, num_streams=2, cuda_malloc=False)
    torch.manual_seed(404)
    dim, hidden = 8, 12
    w_fc1 = torch.randn(hidden * 2, dim)
    w_fc2 = torch.randn(dim, hidden)
    w_n1 = torch.ones(dim)
    w_n2 = torch.ones(dim)

    class _FakeBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = _OffloadedRMSNorm(w_n1)
            self.norm2 = _OffloadedRMSNorm(w_n2)
            self.attn = lambda h, rope_freqs=None, transformer_options=None: torch.zeros_like(h)
            self.mlp = types.SimpleNamespace(fc1=_OffloadedLinear(w_fc1), fc2=_OffloadedLinear(w_fc2))
            self.mods = tuple(torch.randn(1, dim) * 0.2 for _ in range(6))

        def adaln_proj(self, _t):
            return self.mods

    monkeypatch.setattr(accelerate, "_kitchen", lambda: None)
    blk = _FakeBlock()
    base_x = torch.randn(5, dim)
    hs = [base_x.clone(), base_x.clone(), base_x.clone()]
    refgen._run_h3_image_block_views(blk, hs, None, [[(0, 5, 0)]] * 3, [None, None, None], [{}, {}, {}], 0)

    assert torch.equal(hs[0], hs[1])
    assert torch.equal(hs[0], hs[2])
    assert harness.max_concurrent == 1


class _StandinModelPrefetch:
    """Faithful stand-in for `comfy.model_prefetch` tracking pins, `_prefetch` markers, and malloc graphs."""

    def __init__(self, compile_allocs=False, fail_cleanup=False):
        self.compile_allocs = compile_allocs
        self.fail_cleanup = fail_cleanup
        self.PREFETCH_QUEUES = []
        self.pinned = []
        self.pin_history = []
        self.unpin_history = []
        self.final_pop_calls = 0
        self.cleanup_prefetch_queues_calls = 0
        self.cleanup_malloc_graph_calls = 0
        self.malloc_graph_active = False

    def malloc_graph_enabled(self, _device):
        return self.compile_allocs

    @contextlib.contextmanager
    def malloc_graph_scope(self, _device):
        self.malloc_graph_active = True
        try:
            yield
        except BaseException:
            self.cleanup_malloc_graph()
            raise
        else:
            self.malloc_graph_active = False

    def cleanup_malloc_graph(self):
        self.cleanup_malloc_graph_calls += 1
        self.malloc_graph_active = False

    def make_prefetch_queue(self, blocks, _device, opts):
        if not opts.get("prefetch_dynamic_vbars", False):
            return None
        q = [None] + list(blocks) + [None]
        self.PREFETCH_QUEUES.append(q)
        return q

    def _cleanup_prefetched_modules(self, block, comfy_modules):
        for m in comfy_modules:
            if hasattr(m, "_prefetch"):
                delattr(m, "_prefetch")
        if block in self.pinned:
            self.pinned.remove(block)
        self.unpin_history.append(block.name)

    def prefetch_queue_pop(self, queue, _device, module, _dtype=None, **_kw):
        if module is None:
            self.final_pop_calls += 1
        if queue is None:
            return
        prefetch = queue[1]
        consumed = queue.pop(0)
        if consumed is not None:
            _stream, (prev_block, prev_mods) = consumed
            self._cleanup_prefetched_modules(prev_block, prev_mods)
        if prefetch is not None:
            mods = [s for s in prefetch.modules() if hasattr(s, "_v")]
            for s in mods:
                s._prefetch = {"signature": f"sig:{prefetch.name}"}
            self.pinned.append(prefetch)
            self.pin_history.append(prefetch.name)
            queue[0] = (None, (prefetch, mods))

    def cleanup_prefetch_queues(self):
        self.cleanup_prefetch_queues_calls += 1
        queues = self.PREFETCH_QUEUES
        self.PREFETCH_QUEUES = []
        self.cleanup_malloc_graph()
        for q in queues:
            head = q[0] if q else None
            if isinstance(head, tuple) and len(head) == 2 and isinstance(head[1], tuple):
                block, mods = head[1]
                self._cleanup_prefetched_modules(block, mods)
        if self.fail_cleanup:
            raise RuntimeError("cleanup_prefetch_queues boom")


def _setup_batched_refgen_env(monkeypatch, prefetch_standin, n_blocks=3, steps=2):
    class _VbarBlock(torch.nn.Module):
        def __init__(self, name):
            super().__init__()
            self.name = name
            self.attn = types.SimpleNamespace(comfy_attention=None)
            self.lin = torch.nn.Linear(4, 4, bias=False)
            self.lin._v = ("vbar", name)

    class _FakePackedLayout:
        def __init__(self, text_len, _t, lat_h, lat_w, _a, refs=None):
            n_vid = (lat_h // 2) * (lat_w // 2)
            self.seq_len = text_len + n_vid
            self.segments = [(0, text_len, "text"), (text_len, self.seq_len, "video")]
            self.position_ids = torch.zeros(self.seq_len, 3)
            self.img_update = torch.ones(n_vid, dtype=torch.bool)

    class _FakeH3ImageModel:
        def __init__(self):
            self.blocks = [_VbarBlock(f"b{i}") for i in range(n_blocks)]
            self.patch_size = (1, 2, 2)
            self.hidden_size = 4
            self.latents_dim = 24
            self.pdd_sigmas = ()

        def preprocess_text_embeds(self, t):
            return t

        def rope_freqs(self, pos_ids, _device):
            return pos_ids

        def _cond_video_rows(self, _payload, _device):
            return None

        def _time_embedding(self, unique_t, device, dtype):
            return torch.zeros(len(unique_t), 4, device=device, dtype=dtype)

        def video_patch_proj(self, rows):
            return torch.zeros(rows.shape[0], self.hidden_size, device=rows.device, dtype=rows.dtype)

        def final_layer(self, h, _t_emb, vid_seg, *_a):
            va, vb, _ = vid_seg
            return (torch.zeros(vb - va, self.latents_dim * 4, device=h.device, dtype=h.dtype),)

    class _FakeH3ImageBase:
        def get_dtype_inference(self):
            return torch.float32

        def process_latent_in(self, x):
            return x

        def process_latent_out(self, x):
            return x

    class _FakeModelSampling:
        def noise_scaling(self, _sigma, noise, _lat, max_denoise=True):
            return noise

        def timestep(self, sigma):
            return sigma * 1000.0

        def calculate_input(self, _sigma, x):
            return x

        def calculate_denoised(self, _sigma, model_out, x):
            return x - model_out

    class _FakeModelPatcher:
        def __init__(self, dm):
            self._dm = dm
            self.model = _FakeH3ImageBase()
            self.load_device = torch.device("cpu")
            self.model_options = {"transformer_options": {}}
            self.wrappers = {}
            self.callbacks = {}
            self.pre_run_calls = 0
            self.cleanup_calls = 0

        def get_model_object(self, name):
            if name == "diffusion_model":
                return self._dm
            if name == "model_sampling":
                return _FakeModelSampling()
            return None

        def clone(self):
            c = _FakeModelPatcher(self._dm)
            c.model = self.model
            c.load_device = self.load_device
            c.model_options = copy.deepcopy(self.model_options)
            c.wrappers = {k: {k1: list(v1) for k1, v1 in v.items()} for k, v in self.wrappers.items()}
            c.callbacks = {k: {k1: list(v1) for k1, v1 in v.items()} for k, v in self.callbacks.items()}
            return c

        def set_model_patch_replace(self, patch, name, block_name, number):
            pr = self.model_options.setdefault("transformer_options", {}).setdefault("patches_replace", {})
            pr.setdefault(name, {})[(block_name, number)] = patch

        def set_model_optimized_attention(self, fn):
            def override(_, *args, **kwargs):
                return fn(*args, **kwargs)
            self.model_options.setdefault("transformer_options", {})["optimized_attention_override"] = override

        def add_wrapper(self, wrapper_type, wrapper):
            self.add_wrapper_with_key(wrapper_type, None, wrapper)

        def add_wrapper_with_key(self, wrapper_type, key, wrapper):
            self.wrappers.setdefault(wrapper_type, {}).setdefault(key, []).append(wrapper)

        def remove_wrappers_with_key(self, wrapper_type, key):
            self.wrappers.get(wrapper_type, {}).pop(key, None)

        def add_callback(self, call_type, cb):
            self.add_callback_with_key(call_type, None, cb)

        def add_callback_with_key(self, call_type, key, cb):
            self.callbacks.setdefault(call_type, {}).setdefault(key, []).append(cb)

        def remove_callbacks_with_key(self, call_type, key):
            self.callbacks.get(call_type, {}).pop(key, None)

        def memory_required(self, _shape):
            return 0

        def is_dynamic(self):
            return True

        def pre_run(self):
            self.pre_run_calls += 1

        def cleanup(self):
            self.cleanup_calls += 1

    minimax_mod = types.ModuleType("comfy.ldm.minimax.model")
    minimax_mod.MiniMaxH3Model = _FakeH3ImageModel
    minimax_mod.MiniMaxH3ImageModel = _FakeH3ImageModel
    minimax_mod.PackedLayout = _FakePackedLayout
    minimax_mod.SEG_TAG = {"text": 0, "video": 1, "ref_img": 2}
    minimax_mod.VISUAL_COND_TIMESTEP = 0.0
    minimax_mod._tag_runs = lambda a, b, base, _tags: [(a, b, base)]
    minimax_mod.patchify_video = lambda x, _ps: torch.zeros((x.shape[3] // 2) * (x.shape[4] // 2), 96)
    minimax_mod.rope_rotation_table = lambda angles, _dtype: angles
    minimax_mod.unpatchify_video = lambda pred, lt, lh, lw, c, _ps: torch.zeros(1, c, lt, lh * 2, lw * 2, dtype=pred.dtype)

    mb_mod = types.ModuleType("comfy.model_base")
    mb_mod.MiniMaxH3Image = _FakeH3ImageBase

    common_dit_mod = types.ModuleType("comfy.ldm.common_dit")
    common_dit_mod.pad_to_patch_size = lambda x, _ps: x

    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax", types.ModuleType("comfy.ldm.minimax"))
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax.model", minimax_mod)
    monkeypatch.setitem(sys.modules, "comfy.model_base", mb_mod)
    monkeypatch.setitem(sys.modules, "comfy.ldm.common_dit", common_dit_mod)
    monkeypatch.setattr(refgen.comfy.ldm, "common_dit", common_dit_mod, raising=False)
    monkeypatch.setattr(refgen.comfy, "model_prefetch", prefetch_standin, raising=False)
    monkeypatch.setattr(refgen.comfy.model_management, "intermediate_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(refgen.comfy.model_management, "load_models_gpu", lambda *a, **k: None)
    monkeypatch.setattr(refgen.comfy.model_management, "cuda_device_context", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr(refgen.comfy.samplers, "calculate_sigmas", lambda _ms, _sched, n: torch.linspace(1.0, 0.1, n + 1))
    monkeypatch.setattr(refgen.comfy.sample, "fix_empty_latent_channels", lambda _m, lat: lat)
    monkeypatch.setattr(refgen.comfy.sample, "prepare_noise", lambda lat, _seed: torch.zeros_like(lat))
    monkeypatch.setattr(accelerate, "_dense_int8_attention", lambda device=None: None)

    dm = _FakeH3ImageModel()
    model = _FakeModelPatcher(dm)
    conds = [[[torch.zeros(1, 2, 4), {}]], [[torch.zeros(1, 2, 4), {}]]]
    slots = [(0, "front portrait"), (1, "three-quarter left")]
    sizes = [(64, 64), (64, 64)]
    pbar = types.SimpleNamespace(update=lambda _n: None)
    return model, dm, slots, sizes, conds, steps, pbar


@pytest.mark.parametrize("compile_allocs", [False, True])
def test_sample_views_batched_prefetch_cleanup_on_mid_loop_exception(monkeypatch, compile_allocs):
    """If a block raises mid-loop, _sample_views_batched must NOT pop/pin the next block and must clean up prefetch queues."""
    pf = _StandinModelPrefetch(compile_allocs=compile_allocs)
    model, dm, slots, sizes, conds, steps, pbar = _setup_batched_refgen_env(monkeypatch, pf, n_blocks=3, steps=2)

    def fail_on_block_0(block, *_a, **_kw):
        assert hasattr(block.lin, "_prefetch")
        raise RuntimeError("simulated OOM on block 0")

    monkeypatch.setattr(refgen, "_run_h3_image_block_views", fail_on_block_0)

    with pytest.raises(RuntimeError, match="simulated OOM on block 0"):
        refgen._sample_views_batched(model, slots, sizes, conds, None, None, 0, steps, pbar)

    # Next queued block (b1) must NEVER have been popped or pinned during exception unwind
    assert pf.pin_history == ["b0"]
    assert pf.final_pop_calls == 0
    # Interrupted block (b0) was unpinned and its _prefetch state cleared by cleanup_prefetch_queues()
    assert pf.pinned == []
    assert pf.unpin_history == ["b0"]
    assert pf.PREFETCH_QUEUES == []
    assert pf.cleanup_prefetch_queues_calls == 1
    assert not pf.malloc_graph_active
    assert all(not hasattr(b.lin, "_prefetch") for b in dm.blocks)
    assert model.cleanup_calls == 1


def test_sample_views_batched_prefetch_normal_completion(monkeypatch):
    """On a normal run, the draining pop runs after each step's block loop and cleanup_prefetch_queues runs on exit."""
    pf = _StandinModelPrefetch(compile_allocs=True)
    model, dm, slots, sizes, conds, steps, pbar = _setup_batched_refgen_env(monkeypatch, pf, n_blocks=3, steps=2)

    seen = []

    def ok_block(block, *_a, **_kw):
        assert hasattr(block.lin, "_prefetch")
        seen.append(block.name)

    monkeypatch.setattr(refgen, "_run_h3_image_block_views", ok_block)

    out = refgen._sample_views_batched(model, slots, sizes, conds, None, None, 0, steps, pbar)

    assert len(out) == 2
    assert seen == ["b0", "b1", "b2", "b0", "b1", "b2"]
    assert pf.pin_history == ["b0", "b1", "b2", "b0", "b1", "b2"]
    assert pf.unpin_history == ["b0", "b1", "b2", "b0", "b1", "b2"]
    assert pf.final_pop_calls == 2
    assert pf.pinned == []
    assert pf.PREFETCH_QUEUES == []
    assert pf.cleanup_prefetch_queues_calls == 1
    assert not pf.malloc_graph_active
    assert all(not hasattr(b.lin, "_prefetch") for b in dm.blocks)
    assert model.cleanup_calls == 1


def test_sample_views_batched_runs_model_cleanup_even_if_prefetch_cleanup_raises(monkeypatch):
    pf = _StandinModelPrefetch(compile_allocs=False, fail_cleanup=True)
    model, dm, slots, sizes, conds, steps, pbar = _setup_batched_refgen_env(monkeypatch, pf, n_blocks=2, steps=1)
    monkeypatch.setattr(refgen, "_run_h3_image_block_views", lambda *_a, **_kw: None)

    with pytest.raises(RuntimeError, match="cleanup_prefetch_queues boom"):
        refgen._sample_views_batched(model, slots, sizes, conds, None, None, 0, steps, pbar)

    assert pf.cleanup_prefetch_queues_calls == 1
    assert model.cleanup_calls == 1
    assert all(not hasattr(b.lin, "_prefetch") for b in dm.blocks)


def _build_qkv_test_block(
    monkeypatch,
    harness,
    *,
    w_qkv,
    w_out,
    w_norm1,
    norm1_offloaded,
    vbar=False,
    prefetched=False,
    sparse=False,
    producer_chunk=44,
    chunk_size=44,
    use_fused_adaln=False,
):
    heads, head_dim = 2, 4
    dim = heads * head_dim
    hidden = 8
    device = w_qkv.device
    w_fc1 = torch.zeros(hidden * 2, dim, dtype=w_qkv.dtype, device=device)
    w_fc2 = torch.zeros(dim, hidden, dtype=w_qkv.dtype, device=device)

    class _FakeAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = heads
            self.head_dim = head_dim
            self.qkv_proj = _OffloadedLinear(w_qkv, vbar=vbar, prefetched=prefetched)
            self.out_proj = _OffloadedLinear(w_out, vbar=vbar, prefetched=prefetched)
            self.q_norm = torch.nn.RMSNorm(head_dim, device=device, dtype=w_qkv.dtype)
            self.k_norm = torch.nn.RMSNorm(head_dim, device=device, dtype=w_qkv.dtype)
            self.comfy_attention = None

        def forward(self, h, rope_freqs=None, transformer_options=None):
            raise AssertionError("expected chunked sparse or dense QKV path")

    class _FakeBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if norm1_offloaded:
                self.norm1 = _OffloadedRMSNorm(w_norm1, vbar=vbar, prefetched=prefetched)
            else:
                self.norm1 = _OffloadedRMSNorm(w_norm1, resident=True)
            self.norm2 = torch.nn.RMSNorm(dim, device=device, dtype=w_qkv.dtype)
            self.attn = _FakeAttention()
            self.mlp = types.SimpleNamespace(
                fc1=_OffloadedLinear(w_fc1, vbar=vbar, prefetched=prefetched),
                fc2=_OffloadedLinear(w_fc2, vbar=vbar, prefetched=prefetched),
            )
            self.mods = (
                torch.randn(2, dim, dtype=w_qkv.dtype, device=device) * 0.2,  # shift_msa
                torch.randn(2, dim, dtype=w_qkv.dtype, device=device) * 0.2,  # scale_msa
                torch.ones(2, dim, dtype=w_qkv.dtype, device=device),         # gate_msa
                torch.zeros(2, dim, dtype=w_qkv.dtype, device=device),        # shift_mlp
                torch.zeros(2, dim, dtype=w_qkv.dtype, device=device),        # scale_mlp
                torch.zeros(2, dim, dtype=w_qkv.dtype, device=device),        # gate_mlp
            )

        def adaln_proj(self, _t):
            return self.mods

    captured = {"qkv": [], "qkv_max_concurrent": 0}

    class _FakeKitchen:
        def rms_rope_split_half_(self, q, k, rf, qw, kw, epsilon=1e-6, rot_dim=0):
            pass

        def sol_attn_chunked(self, *a, **k):
            pass

        def sol_attn_is_available(self, _dev=None):
            return sparse

    if use_fused_adaln:
        def _fake_rms_adaln(inp, eff_scale, shift, eps=1e-6):
            normed = torch.nn.functional.rms_norm(inp.float(), (inp.shape[-1],), None, eps)
            return (normed * (1.0 + eff_scale.float()) + shift.float()).to(inp.dtype)

        _FakeKitchen.rms_adaln = staticmethod(_fake_rms_adaln)
        monkeypatch.setattr(accelerate, "_can_use_rms_adaln", lambda fn, _x: fn is not None)

    class _Container:
        def __init__(self, t):
            self.t = t

    def fake_opt_attn(qc, kc, vc, _heads, **_kw):
        captured["qkv_max_concurrent"] = harness.max_concurrent
        q = qc.t.squeeze(0).transpose(0, 1).reshape(-1, dim)
        k = kc.t.squeeze(0).transpose(0, 1).reshape(-1, dim)
        v = vc.t.squeeze(0).transpose(0, 1).reshape(-1, dim)
        captured["qkv"].append(torch.cat([q, k, v], dim=-1).clone())
        return (q + 2.0 * k + 3.0 * v).unsqueeze(0)

    class _FakeSparsePatch:
        def __init__(self):
            self.pooled = {}
            self.sigma_start = 1.0

        def reset(self):
            self.pooled.clear()

        def sinks(self, _opts, _n_tokens):
            return (0, 0), (0, 0)

        def sol_attn_chunked(self, _skey, chunks_fn, n_tokens, n_heads, _rope, _qk_w, **_kw):
            parts = list(chunks_fn())
            captured["qkv_max_concurrent"] = harness.max_concurrent
            full_qkv = torch.cat(parts, dim=0)
            captured["qkv"].append(full_qkv.clone())
            q, k, v = full_qkv.split(dim, dim=-1)
            return (q + 2.0 * k + 3.0 * v).view(n_tokens, n_heads, head_dim)

    blk = _FakeBlock()
    base = _setup_minimal_accel_model(monkeypatch, blk)
    base.load_device = device
    minimax_mod = sys.modules["comfy.ldm.minimax.model"]
    minimax_mod.Attention = _FakeAttention
    monkeypatch.setattr(accelerate, "_kitchen", lambda: _FakeKitchen())
    monkeypatch.setattr(accelerate.mm, "cast_to", lambda t, device=None: t.to(device) if device is not None else t)
    monkeypatch.setattr(accelerate.comfy.ldm.modules.attention, "AttentionTensorContainer", _Container, raising=False)
    monkeypatch.setattr(accelerate.comfy.ldm.modules.attention, "optimized_attention", fake_opt_attn, raising=False)
    if sparse:
        sp = _FakeSparsePatch()
        monkeypatch.setattr(
            accelerate,
            "_new_sparse_patch",
            lambda *_a, **_kw: (sp, lambda *_ea, **_ek: True, producer_chunk),
        )
        mode = "auto"
    else:
        mode = "dense int8"

    patched = accelerate.apply_h3_acceleration(base, mode=mode, chunk_size=chunk_size)
    block_patch = patched.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 0)]
    return blk, block_patch, captured


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("seg_kind", ["scalar", "tensor"])
@pytest.mark.parametrize(
    "num_streams,cuda_malloc,vbar,prefetched,norm1_offloaded,expect_hoist",
    [
        (1, False, False, False, True, False),
        (2, False, False, False, True, False),
        (1, True, True, False, True, False),
        (2, True, True, False, True, False),
        (2, False, False, False, False, True),
        (1, False, True, True, True, True),
        (0, False, False, False, True, True),
        (2, True, False, False, True, True),
    ],
)
def test_accelerate_qkv_loops_guard_offloaded_norm1(
    monkeypatch, sparse, seg_kind, num_streams, cuda_malloc, vbar, prefetched, norm1_offloaded, expect_hoist
):
    """Both sparse chunks() and dense chunked QKV loops avoid stream-buffer clobbering by block.norm1."""
    harness = _install_cast_harness(monkeypatch, num_streams=num_streams, cuda_malloc=cuda_malloc)
    torch.manual_seed(505)
    dim = 8
    w_qkv = torch.randn(dim * 3, dim)
    w_out = torch.eye(dim)
    w_norm1 = torch.randn(dim) * 0.5 + 1.0

    # 132 tokens split into 3 chunks of 44 tokens. For tensor-indexed segments, an alternating [0, 1] * 66
    # mask has 132 runs (> _rle_mod_segments max_runs=64), so _rle_mod_segments preserves it as a LongTensor.
    n_tokens = 132
    chunk_size = 44
    blk, block_patch, captured = _build_qkv_test_block(
        monkeypatch,
        harness,
        w_qkv=w_qkv,
        w_out=w_out,
        w_norm1=w_norm1,
        norm1_offloaded=norm1_offloaded,
        vbar=vbar,
        prefetched=prefetched,
        sparse=sparse,
        producer_chunk=chunk_size,
        chunk_size=chunk_size,
    )

    chunk_x = torch.randn(chunk_size, dim)
    x = chunk_x.repeat(3, 1)
    rf = torch.zeros(1, n_tokens, 2, 1, 2)
    if seg_kind == "scalar":
        mod_segments = [(0, n_tokens, 0)]
        rows = torch.zeros(n_tokens, dtype=torch.long)
    else:
        rows = torch.tensor([0, 1] * (n_tokens // 2), dtype=torch.long)
        mod_segments = [(0, n_tokens, rows)]

    shift_msa, scale_msa = blk.mods[0], blk.mods[1]
    h_ref = torch.nn.functional.rms_norm(x, (dim,), w_norm1, blk.norm1.eps) * (1.0 + scale_msa[rows]) + shift_msa[rows]
    expected_qkv = torch.nn.functional.linear(h_ref, w_qkv)

    block_patch(
        {"img": x.clone(), "t_emb": None, "mod_segments": mod_segments, "rope_freqs": rf, "transformer_options": {}},
        {"original_block": None},
    )

    assert len(captured["qkv"]) == 1
    got_qkv = captured["qkv"][0]
    assert torch.equal(got_qkv[0:chunk_size], got_qkv[chunk_size:2 * chunk_size])
    assert torch.equal(got_qkv[0:chunk_size], got_qkv[2 * chunk_size:3 * chunk_size])
    assert torch.allclose(got_qkv, expected_qkv, atol=1e-5)

    if expect_hoist:
        assert harness.cast_counts[blk.attn.qkv_proj] == 1
    else:
        assert captured["qkv_max_concurrent"] == 1
        assert harness.cast_counts[blk.attn.qkv_proj] == 3


def test_cast_linear_once_loop_ops_keeps_resident_linear_hoisted(monkeypatch):
    """A resident linear does not live in a stream buffer, so an offloaded loop op must not disable its hoist."""
    harness = _install_cast_harness(monkeypatch, num_streams=1, cuda_malloc=False)
    w = torch.randn(6, 4)
    lin = _OffloadedLinear(w)
    lin.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    off_norm = _OffloadedRMSNorm(torch.ones(4))
    x = torch.randn(3, 4)

    with accelerate._cast_linear_once(lin, x, loop_ops=(off_norm,)) as prep:
        assert prep is not None
        assert harness.cast_counts[lin] == 1

    off_lin = _OffloadedLinear(w)
    with accelerate._cast_linear_once(off_lin, x, loop_ops=(off_norm,)) as prep:
        assert prep is None
        assert harness.cast_counts.get(off_lin, 0) == 0


@pytest.mark.parametrize(
    "wrapper_type",
    [
        "sampler_sample",
        "outer_sample",
        "prepare_sampling",
        "predict_noise",
        "calc_cond_batch",
        "apply_model",
        "diffusion_model",
    ],
)
@pytest.mark.parametrize("location", ["model", "transformer_options"])
def test_sample_views_batched_falls_back_on_any_wrapper_location_and_type(monkeypatch, wrapper_type, location):
    """Any non-empty wrapper list on `model.wrappers` or `transformer_options['wrappers']` forces common_ksampler."""
    pf = _StandinModelPrefetch(compile_allocs=False)
    model, _dm, slots, sizes, conds, steps, pbar = _setup_batched_refgen_env(monkeypatch, pf, n_blocks=1, steps=1)
    monkeypatch.setattr(refgen, "_run_h3_image_block_views", lambda *_a, **_kw: None)

    sentinel = lambda executor, *a, **k: executor(*a, **k)
    if location == "model":
        model.add_wrapper_with_key(wrapper_type, "ext_key", sentinel)
    else:
        t_opts = model.model_options["transformer_options"]
        t_opts.setdefault("wrappers", {}).setdefault(wrapper_type, {})["ext_key"] = [sentinel]

    out = refgen._sample_views_batched(model, slots, sizes, conds, None, None, 0, steps, pbar)
    assert out is None
    assert model.pre_run_calls == 0


@pytest.mark.parametrize("order", ["stopwatch_only", "fast_then_stopwatch", "stopwatch_then_fast"])
def test_sample_views_batched_falls_back_for_stopwatch_even_with_fast_sampling(monkeypatch, order):
    """Stopwatch (H3 Pro) installs SAMPLER_SAMPLE on model.wrappers; batched path must bail so Stopwatch times runs."""
    pf = _StandinModelPrefetch(compile_allocs=False)
    model, _dm, slots, sizes, conds, steps, pbar = _setup_batched_refgen_env(monkeypatch, pf, n_blocks=1, steps=1)
    monkeypatch.setattr(refgen, "_run_h3_image_block_views", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        accelerate.comfy.patcher_extension,
        "CallbacksMP",
        types.SimpleNamespace(ON_CLEANUP="on_cleanup"),
    )
    monkeypatch.setattr(
        accelerate.comfy.patcher_extension,
        "WrappersMP",
        types.SimpleNamespace(SAMPLER_SAMPLE="sampler_sample"),
    )
    monkeypatch.setattr(accelerate, "_kitchen", lambda: None)
    monkeypatch.setattr(race.io, "NodeOutput", lambda *args, **kw: args)

    if order == "stopwatch_only":
        timed_model, _laps = race.Stopwatch.execute(model, "refgen")
    elif order == "fast_then_stopwatch":
        fast = accelerate.apply_h3_acceleration(model, mode="dense int8")
        timed_model, _laps = race.Stopwatch.execute(fast, "refgen")
    else:
        timed, _laps = race.Stopwatch.execute(model, "refgen")
        timed_model = accelerate.apply_h3_acceleration(timed, mode="dense int8")

    out = refgen._sample_views_batched(timed_model, slots, sizes, conds, None, None, 0, steps, pbar)
    assert out is None


@pytest.mark.parametrize("location", ["model", "transformer_options"])
@pytest.mark.parametrize("cb_type", ["on_prepare_state", "on_cleanup"])
def test_sample_views_batched_falls_back_on_external_callbacks(monkeypatch, location, cb_type):
    """Non-empty callbacks on `model.callbacks` or `transformer_options['callbacks']` force common_ksampler."""
    pf = _StandinModelPrefetch(compile_allocs=False)
    model, _dm, slots, sizes, conds, steps, pbar = _setup_batched_refgen_env(monkeypatch, pf, n_blocks=1, steps=1)
    monkeypatch.setattr(refgen, "_run_h3_image_block_views", lambda *_a, **_kw: None)

    cb = lambda *_a, **_k: None
    if location == "model":
        model.add_callback_with_key(cb_type, "ext_cb", cb)
    else:
        t_opts = model.model_options["transformer_options"]
        t_opts.setdefault("callbacks", {}).setdefault(cb_type, {})["ext_cb"] = [cb]

    out = refgen._sample_views_batched(model, slots, sizes, conds, None, None, 0, steps, pbar)
    assert out is None
    assert model.pre_run_calls == 0


def test_sample_views_batched_ignores_empty_wrapper_and_callback_buckets(monkeypatch):
    """Empty nested dicts left behind by remove_wrappers_with_key / remove_callbacks_with_key must not disable batching."""
    pf = _StandinModelPrefetch(compile_allocs=False)
    model, _dm, slots, sizes, conds, steps, pbar = _setup_batched_refgen_env(monkeypatch, pf, n_blocks=1, steps=1)
    monkeypatch.setattr(refgen, "_run_h3_image_block_views", lambda *_a, **_kw: None)

    model.wrappers = {"sampler_sample": {}, "diffusion_model": {"cleared": []}}
    model.callbacks = {"on_cleanup": {}, "on_prepare_state": {None: []}}
    t_opts = model.model_options["transformer_options"]
    t_opts["wrappers"] = {"outer_sample": {}, "apply_model": {"k": []}}
    t_opts["callbacks"] = {"on_prepare_state": {}}

    out = refgen._sample_views_batched(model, slots, sizes, conds, None, None, 0, steps, pbar)
    assert out is not None and len(out) == 2
    assert model.pre_run_calls == 1


def test_read_norm_weight_f32_fast_path_vbar_meta_copy_and_patches(monkeypatch):
    """_read_norm_weight_f32 keeps resident bf16 fast, reads meta/VBAR fp32 into a standalone copy, and runs patches."""
    harness = _install_cast_harness(monkeypatch, num_streams=1, cuda_malloc=False)
    x_bf16 = torch.randn(4, 16, dtype=torch.bfloat16)
    x_f32 = torch.randn(4, 5376, dtype=torch.float32)

    # 1. Resident unpatched bf16 norm stays on the fast path without entering CastBiasWeightContext.
    res_w = torch.randn(16, dtype=torch.bfloat16)
    res_norm = _OffloadedRMSNorm(res_w, resident=True)
    got_res = accelerate._read_norm_weight_f32(res_norm, x_bf16)
    assert got_res is not None
    assert got_res.dtype == torch.float32
    assert torch.equal(got_res, res_w.float())
    assert harness.cast_counts.get(res_norm, 0) == 0

    # 2. VBAR fp32 norm (5376 * 4 = 21504 bytes > 16 KB) with weight on meta uses CastBiasWeightContext and
    # returns a standalone fp32 copy that survives the single stream buffer being overwritten by the next cast.
    vbar_w = torch.linspace(0.5, 2.5, 5376, dtype=torch.float32)
    vbar_norm = _OffloadedRMSNorm(vbar_w, vbar=True, prefetched=False)
    assert vbar_norm.weight.is_meta
    got_vbar = accelerate._read_norm_weight_f32(vbar_norm, x_f32)
    assert got_vbar is not None
    assert got_vbar.dtype == torch.float32
    assert torch.equal(got_vbar, vbar_w)
    assert harness.cast_counts[vbar_norm] == 1
    assert harness.active == 0

    # Overwrite the single shared stream buffer with a different module cast; standalone copy must stay intact.
    clobber = _OffloadedRMSNorm(torch.full((5376,), -99.0, dtype=torch.float32), vbar=True, prefetched=False)
    with accelerate.comfy.ops.CastBiasWeightContext(clobber, device=x_f32.device, dtype=torch.float32):
        pass
    assert torch.equal(got_vbar, vbar_w)

    # 3. weight_function on a resident norm is NOT bypassed.
    patched_norm = _OffloadedRMSNorm(res_w, resident=True)
    patched_norm.weight_function = [lambda w: w * 2.0 + 0.5]
    got_patched = accelerate._read_norm_weight_f32(patched_norm, x_bf16)
    assert torch.allclose(got_patched, (res_w * 2.0 + 0.5).float())
    assert harness.cast_counts[patched_norm] == 1

    # 4. weight_lowvram_function on a VBAR norm is NOT bypassed.
    lowvram_norm = _OffloadedRMSNorm(vbar_w, vbar=True, prefetched=False)
    lowvram_norm.weight_lowvram_function = lambda w: w + 3.0
    got_lowvram = accelerate._read_norm_weight_f32(lowvram_norm, x_f32)
    assert torch.equal(got_lowvram, vbar_w + 3.0)
    assert harness.cast_counts[lowvram_norm] == 1

    # 5. comfy_force_forward or overridden forward returns None so the caller falls back to unfused norm(x).
    bypass_norm = _OffloadedRMSNorm(res_w, resident=True)
    bypass_norm.comfy_force_forward = True
    assert accelerate._read_norm_weight_f32(bypass_norm, x_bf16) is None

    custom_fwd_norm = _OffloadedRMSNorm(res_w, resident=True)
    custom_fwd_norm.forward = lambda inp: inp
    assert accelerate._read_norm_weight_f32(custom_fwd_norm, x_bf16) is None


def test_mod_chunk_falls_back_when_w_f32_is_none():
    """If _read_norm_weight_f32 returns None, _mod_chunk must run norm(x) rather than invoking ck_rms_adaln."""
    x = torch.randn(4, 8)
    norm = torch.nn.RMSNorm(8)
    scale = torch.randn(1, 8) * 0.2
    shift = torch.randn(1, 8) * 0.2

    def boom(*_a, **_k):
        raise AssertionError("ck_rms_adaln should not run when w_f32 is None")

    out = accelerate._mod_chunk(x, 0, 4, [(0, 4, 0)], norm, None, scale, shift, x.dtype, boom)
    expected = norm(x) * (1.0 + scale[0]) + shift[0]
    assert torch.allclose(out, expected, atol=1e-6)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("seg_kind", ["scalar", "tensor"])
def test_accelerate_fused_norm_meta_vbar_and_tensor_seg_qkv_guard(monkeypatch, sparse, seg_kind):
    """With fused ck_rms_adaln: meta/VBAR fp32 norm + weight_function work; scalar keeps qkv hoisted, tensor seg guards it."""
    harness = _install_cast_harness(monkeypatch, num_streams=2, cuda_malloc=False)
    torch.manual_seed(606)
    dim = 8
    w_qkv = torch.randn(dim * 3, dim, dtype=torch.float32)
    w_out = torch.eye(dim, dtype=torch.float32)
    w_norm1 = torch.randn(dim, dtype=torch.float32) * 0.5 + 1.0

    n_tokens = 132
    chunk_size = 44
    blk, block_patch, captured = _build_qkv_test_block(
        monkeypatch,
        harness,
        w_qkv=w_qkv,
        w_out=w_out,
        w_norm1=w_norm1,
        norm1_offloaded=True,
        vbar=True,
        prefetched=False,
        sparse=sparse,
        producer_chunk=chunk_size,
        chunk_size=chunk_size,
        use_fused_adaln=True,
    )
    # Attach a weight_function on norm1 to confirm fused path honors it too.
    blk.norm1.weight_function = [lambda w: w * 1.5]
    effective_w1 = w_norm1 * 1.5

    chunk_x = torch.randn(chunk_size, dim, dtype=torch.float32)
    x = chunk_x.repeat(3, 1)
    rf = torch.zeros(1, n_tokens, 2, 1, 2, dtype=torch.float32)
    if seg_kind == "scalar":
        mod_segments = [(0, n_tokens, 0)]
        rows = torch.zeros(n_tokens, dtype=torch.long)
    else:
        rows = torch.tensor([0, 1] * (n_tokens // 2), dtype=torch.long)
        mod_segments = [(0, n_tokens, rows)]

    shift_msa, scale_msa = blk.mods[0], blk.mods[1]
    h_ref = (
        torch.nn.functional.rms_norm(x, (dim,), effective_w1, blk.norm1.eps) * (1.0 + scale_msa[rows])
        + shift_msa[rows]
    )
    expected_qkv = torch.nn.functional.linear(h_ref, w_qkv)

    block_patch(
        {"img": x.clone(), "t_emb": None, "mod_segments": mod_segments, "rope_freqs": rf, "transformer_options": {}},
        {"original_block": None},
    )

    assert len(captured["qkv"]) == 1
    got_qkv = captured["qkv"][0]
    assert torch.equal(got_qkv[0:chunk_size], got_qkv[chunk_size:2 * chunk_size])
    assert torch.equal(got_qkv[0:chunk_size], got_qkv[2 * chunk_size:3 * chunk_size])
    assert torch.allclose(got_qkv, expected_qkv, atol=1e-5)
    if seg_kind == "scalar":
        # Fused kernel handled every chunk without calling block.norm1 in the loop, so qkv_proj stayed hoisted.
        assert harness.cast_counts[blk.attn.qkv_proj] == 1
        assert harness.cast_counts[blk.norm1] == 1
    else:
        # Tensor-indexed segments fall back to block.norm1 in the loop, so qkv_proj must not stay hoisted.
        assert captured["qkv_max_concurrent"] == 1
        assert harness.cast_counts[blk.attn.qkv_proj] == 3


def test_accelerate_fused_fallback_for_force_forward_norm_also_guards_qkv_and_mlp(monkeypatch):
    """When comfy_force_forward forces unfused norm1/norm2 under fused ck_rms_adaln, qkv_proj and MLP are guarded."""
    harness = _install_cast_harness(monkeypatch, num_streams=2, cuda_malloc=False)
    torch.manual_seed(707)
    dim = 8
    w_qkv = torch.randn(dim * 3, dim, dtype=torch.float32)
    w_out = torch.eye(dim, dtype=torch.float32)
    w_norm1 = torch.randn(dim, dtype=torch.float32) * 0.5 + 1.0
    w_norm2 = torch.randn(dim, dtype=torch.float32) * 0.5 + 1.0

    n_tokens = 12
    chunk_size = 4
    blk, block_patch, captured = _build_qkv_test_block(
        monkeypatch,
        harness,
        w_qkv=w_qkv,
        w_out=w_out,
        w_norm1=w_norm1,
        norm1_offloaded=True,
        vbar=False,
        prefetched=False,
        sparse=False,
        producer_chunk=chunk_size,
        chunk_size=chunk_size,
        use_fused_adaln=True,
    )
    blk.norm1.comfy_force_forward = True
    blk.norm2 = _OffloadedRMSNorm(w_norm2)
    blk.norm2.comfy_force_forward = True
    w_fc1 = torch.randn(16, dim, dtype=torch.float32)
    w_fc2 = torch.randn(dim, 8, dtype=torch.float32)
    blk.mlp.fc1 = _OffloadedLinear(w_fc1)
    blk.mlp.fc2 = _OffloadedLinear(w_fc2)
    blk.mods = tuple(torch.randn(1, dim, dtype=torch.float32) * 0.2 for _ in range(6))

    chunk_x = torch.randn(chunk_size, dim, dtype=torch.float32)
    x = chunk_x.repeat(3, 1)
    rf = torch.zeros(1, n_tokens, 2, 1, 2, dtype=torch.float32)

    out = block_patch(
        {"img": x.clone(), "t_emb": None, "mod_segments": [(0, n_tokens, 0)], "rope_freqs": rf, "transformer_options": {}},
        {"original_block": None},
    )["img"]

    assert torch.equal(out[0:4], out[4:8])
    assert torch.equal(out[0:4], out[8:12])
    assert captured["qkv_max_concurrent"] == 1
    assert harness.max_concurrent == 1
    assert harness.cast_counts[blk.attn.qkv_proj] == 3
    assert harness.cast_counts[blk.mlp.fc1] == 3
    assert harness.cast_counts[blk.mlp.fc2] == 3



@pytest.mark.parametrize("where", ["cond", "hook_patches", "forced_hooks"])
def test_sample_views_batched_falls_back_for_conditioning_hooks(monkeypatch, where):
    """Hook LoRAs are applied by the stock sampler only, so conds or a model carrying hooks take common_ksampler."""
    pf = _StandinModelPrefetch(compile_allocs=False)
    model, _dm, slots, sizes, conds, steps, pbar = _setup_batched_refgen_env(monkeypatch, pf, n_blocks=1, steps=1)
    monkeypatch.setattr(refgen, "_run_h3_image_block_views", lambda *_a, **_kw: None)
    if where == "cond":
        conds = [[[c[0][0], dict(c[0][1], hooks=object())]] for c in conds]
    elif where == "hook_patches":
        model.hook_patches = {"hook": {}}
    else:
        model.forced_hooks = object()
    assert refgen._sample_views_batched(model, slots, sizes, conds, None, None, 0, steps, pbar) is None
    assert model.pre_run_calls == 0


def test_plan_chunks_accepts_a_tensor_row_before_a_scalar_row():
    rows = torch.arange(80) % 7  # a feathered audio mask: too many runs to compress, so it stays a tensor
    segs = [(0, 20, 1), (20, 100, rows), (100, 400, 0)]
    plan = accelerate._plan_chunks(segs, 8192)
    covered = []
    for kind, c0, c1, _info in plan:
        covered.append((c0, c1))
    assert covered[0][0] == 0 and covered[-1][1] == 400
    assert all(a[1] == b[0] for a, b in zip(covered, covered[1:]))



@pytest.mark.parametrize("where", ["seamless_tiling", "additional_models"])
def test_sample_views_batched_falls_back_for_tiling_and_attached_models(monkeypatch, where):
    pf = _StandinModelPrefetch(compile_allocs=False)
    model, _dm, slots, sizes, conds, steps, pbar = _setup_batched_refgen_env(monkeypatch, pf, n_blocks=1, steps=1)
    monkeypatch.setattr(refgen, "_run_h3_image_block_views", lambda *_a, **_kw: None)
    if where == "seamless_tiling":
        model.model_options["transformer_options"]["seamless_tiling"] = (True, False)
    else:
        model.additional_models = {"multigpu": [object()]}
    assert refgen._sample_views_batched(model, slots, sizes, conds, None, None, 0, steps, pbar) is None
    assert model.pre_run_calls == 0
