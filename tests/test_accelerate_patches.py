import sys
import types

import torch

from minimax_h3_pro import accelerate


def _deepcopy_list_dict(obj):
    """Match ComfyUI's `comfy.utils.deepcopy_list_dict`: copy dicts/lists, share leaf patch objects."""
    if isinstance(obj, dict):
        return {k: _deepcopy_list_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deepcopy_list_dict(v) for v in obj]
    return obj


class _FakeModelSampling:
    def percent_to_sigma(self, percent):
        return 1.0 - float(percent)


class _SharedPatchModelPatcher:
    """ModelPatcher stand-in whose `clone()` shares patch objects and exposes ComfyUI's patch lifecycle methods."""

    def __init__(self, dm):
        self._dm = dm
        self.load_device = torch.device("cuda:0")
        self.model_options = {"transformer_options": {}}
        self.callbacks = {}
        self.wrappers = {}

    def get_model_object(self, name):
        if name == "diffusion_model":
            return self._dm
        if name == "model_sampling":
            return _FakeModelSampling()
        return None

    def clone(self):
        m = _SharedPatchModelPatcher(self._dm)
        m.load_device = self.load_device
        m.model_options = _deepcopy_list_dict(self.model_options)
        m.callbacks = {k: {k1: list(v1) for k1, v1 in v.items()} for k, v in self.callbacks.items()}
        m.wrappers = {k: {k1: list(v1) for k1, v1 in v.items()} for k, v in self.wrappers.items()}
        return m

    def set_model_optimized_attention(self, fn):
        def override(_, *args, **kwargs):
            return fn(*args, **kwargs)

        self.model_options.setdefault("transformer_options", {})["optimized_attention_override"] = override

    def set_model_patch_replace(self, patch, name, block_name, number):
        pr = self.model_options.setdefault("transformer_options", {}).setdefault("patches_replace", {})
        pr.setdefault(name, {})[(block_name, number)] = patch

    def add_callback_with_key(self, call_type, key, cb):
        self.callbacks.setdefault(call_type, {}).setdefault(key, []).append(cb)

    def remove_callbacks_with_key(self, call_type, key):
        self.callbacks.get(call_type, {}).pop(key, None)

    def add_wrapper(self, wrapper_type, wrapper):
        self.wrappers.setdefault(wrapper_type, {}).setdefault(None, []).append(wrapper)

    def add_wrapper_with_key(self, wrapper_type, key, wrapper):
        self.wrappers.setdefault(wrapper_type, {}).setdefault(key, []).append(wrapper)

    def remove_wrappers_with_key(self, wrapper_type, key):
        self.wrappers.get(wrapper_type, {}).pop(key, None)

    def model_patches_to(self, device):
        to = self.model_options.get("transformer_options", {})
        for patch_list in to.get("patches_replace", {}).values():
            for k in patch_list:
                if hasattr(patch_list[k], "to"):
                    patch_list[k] = patch_list[k].to(device)

    def model_patches_models(self):
        to = self.model_options.get("transformer_options", {})
        models = []
        for patch_list in to.get("patches_replace", {}).values():
            for k in patch_list:
                if hasattr(patch_list[k], "models"):
                    models += patch_list[k].models()
        return models

    def model_patches_call_function(self, function_name="cleanup", arguments=None):
        arguments = arguments or {}
        to = self.model_options.get("transformer_options", {})
        for patch_list in to.get("patches_replace", {}).values():
            for k in patch_list:
                if hasattr(patch_list[k], function_name):
                    getattr(patch_list[k], function_name)(**arguments)


class _FakeControlPatch:
    """Stand-in for ComfyUI's `MiniMaxH3FunControlPatch`."""

    def __init__(self, name, injection_layers=(0,)):
        self.name = name
        self.model_patch = object()
        self.injection_layers = tuple(injection_layers)
        self.control_latent = torch.zeros(1)
        self.to_calls = []
        self.cleanup_calls = 0
        self.events = []

    def to(self, device_or_dtype):
        self.to_calls.append(device_or_dtype)
        if isinstance(device_or_dtype, torch.device) and self.control_latent is not None:
            self.control_latent = self.control_latent.to(device_or_dtype)
        return self

    def cleanup(self):
        self.cleanup_calls += 1
        self.control_latent = None

    def models(self):
        return [self.model_patch]

    def apply(self, model):
        patched = model.clone()
        patched.add_wrapper("diffusion_model", lambda executor, *a, **k: executor(*a, **k))
        for block_index in self.injection_layers:
            dit = patched.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
            previous = dit.get(("double_block", block_index))
            patched.set_model_patch_replace(
                _FakeControlBlockPatch(self, block_index, previous), "dit", "double_block", block_index
            )
        return patched


class _FakeControlBlockPatch:
    """Stand-in for ComfyUI's `MiniMaxH3FunControlBlockPatch` (`previous`, `models`, `to`, `cleanup`)."""

    def __init__(self, control_patch, block_index, previous):
        self.control_patch = control_patch
        self.block_index = block_index
        self.previous = previous

    def __call__(self, args, extra_args):
        self.control_patch.events.append((self.name, "before", self.block_index))
        if self.previous is None:
            out = extra_args["original_block"](args)
        else:
            out = self.previous(args, extra_args)
        self.control_patch.events.append((self.name, "after", self.block_index))
        return out

    @property
    def name(self):
        return self.control_patch.name

    def to(self, device_or_dtype):
        self.control_patch.to(device_or_dtype)
        if hasattr(self.previous, "to"):
            self.previous = self.previous.to(device_or_dtype)
        return self

    def cleanup(self):
        self.control_patch.cleanup()
        if hasattr(self.previous, "cleanup"):
            self.previous.cleanup()

    def models(self):
        models = self.control_patch.models()
        if hasattr(self.previous, "models"):
            models += self.previous.models()
        return models


class _FakeUpstreamLifecyclePatch:
    """An upstream patch below Fast Sampling that also participates in ComfyUI's lifecycle methods."""

    def __init__(self, label="upstream", replace_on_to=False):
        self.label = label
        self.replace_on_to = replace_on_to
        self.submodel = object()
        self.to_calls = []
        self.cleanup_calls = 0
        self.calls = 0

    def __call__(self, args, extra_args):
        self.calls += 1
        return extra_args["original_block"](args)

    def to(self, device_or_dtype):
        self.to_calls.append(device_or_dtype)
        if self.replace_on_to:
            moved = _FakeUpstreamLifecyclePatch(label=f"{self.label}@{device_or_dtype}", replace_on_to=False)
            moved.submodel = self.submodel
            return moved
        return self

    def cleanup(self):
        self.cleanup_calls += 1

    def models(self):
        return [self.submodel]


def _setup_accel_env(monkeypatch, n_blocks=2):
    class FakeH3Video:
        audio_latents_dim = 32

        def __init__(self):
            self.blocks = [object() for _ in range(n_blocks)]

    class FakeH3Image(FakeH3Video):
        audio_latents_dim = None

    mod = types.ModuleType("comfy.ldm.minimax.model")
    mod.MiniMaxH3Model = FakeH3Video
    mod.MiniMaxH3ImageModel = FakeH3Image
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax", types.ModuleType("comfy.ldm.minimax"))
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax.model", mod)

    class FakeSparsePatch:
        def __init__(self, tau, topk_ratio, vsa, spark_attn, sigma_start, sigma_end, min_tokens, dense_blocks,
                     sink_conditioning, extra_tokens, verbose):
            self.sigma_start = sigma_start

        def reset(self):
            pass

        def sol_attn_chunked(self):
            pass

    sparse_mod = types.ModuleType("comfy_extras.nodes_sparse_attention")
    sparse_mod.SparseAttnPatch = FakeSparsePatch
    sparse_mod.h3_eligible = lambda *a, **k: False
    sparse_mod.PRODUCER_CHUNK = 4096
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_sparse_attention", sparse_mod)

    class FakeKitchen:
        def sol_attn_chunked(self):
            pass

        def sol_attn_is_available(self, device=None):
            return True

    monkeypatch.setattr(accelerate.comfy.patcher_extension, "CallbacksMP",
                        types.SimpleNamespace(ON_CLEANUP="on_cleanup"))
    monkeypatch.setattr(accelerate.comfy.patcher_extension, "WrappersMP",
                        types.SimpleNamespace(SAMPLER_SAMPLE="sampler_sample"))
    monkeypatch.setattr(accelerate, "_kitchen", lambda: FakeKitchen())
    monkeypatch.setattr(accelerate, "_dense_int8_attention", lambda device=None: (lambda *a, **k: None))
    return FakeH3Video


def test_controlnet_then_fast_sampling_forwards_patch_lifecycles(monkeypatch):
    FakeH3Video = _setup_accel_env(monkeypatch, n_blocks=2)
    base = _SharedPatchModelPatcher(FakeH3Video())
    control = _FakeControlPatch("cn1", injection_layers=(0,))
    cn_model = control.apply(base)
    orig_cn_block0 = cn_model.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 0)]

    fast = accelerate.apply_h3_acceleration(cn_model, mode="auto")
    dit = fast.model_options["transformer_options"]["patches_replace"]["dit"]
    b0, b1 = dit[("double_block", 0)], dit[("double_block", 1)]
    assert isinstance(b0, accelerate._H3AccelBlockPatch)
    assert isinstance(b1, accelerate._H3AccelBlockPatch)
    assert b0._h3pro_accel_prev is orig_cn_block0
    assert b1._h3pro_accel_prev is None

    assert fast.model_patches_models() == [control.model_patch]

    fast.model_patches_to(torch.device("cpu"))
    fast.model_patches_to(torch.bfloat16)
    assert control.to_calls == [torch.device("cpu"), torch.bfloat16]
    assert dit[("double_block", 0)] is b0
    assert dit[("double_block", 1)] is b1

    fast.model_patches_call_function("cleanup")
    assert control.cleanup_calls == 1
    assert control.control_latent is None

    stripped, info = accelerate.strip_h3_acceleration(fast)
    assert info["mode"] == "auto"
    assert accelerate.get_acceleration_info(stripped) is None
    assert stripped.model_options["transformer_options"]["patches_replace"]["dit"] == {("double_block", 0): orig_cn_block0}
    assert fast.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 0)] is b0


def test_block_patch_wrapper_forwards_to_replacement_and_handles_plain_callables():
    seen_fast = []

    def fast_wrap(args_in):
        seen_fast.append(args_in["mod_segments"])
        return {"img": args_in["img"]}

    info = {"mode": "dense int8"}
    args = {"img": torch.zeros(4, 2), "mod_segments": [(0, 4, torch.tensor([1, 1, 2, 2]))]}

    # prev=None: empty models, no-op to/cleanup, direct call to fast_wrap with RLE'd mod_segments
    p_none = accelerate._H3AccelBlockPatch(0, None, info, fast_wrap, {}, 8192)
    assert p_none.models() == []
    assert p_none.to(torch.device("cpu")) is p_none
    p_none.cleanup()
    out = p_none(args, {"original_block": lambda a: None})
    assert torch.equal(out["img"], args["img"])
    assert seen_fast[-1] == [(0, 2, 1), (2, 4, 2)]

    # plain callable without lifecycle methods
    plain_calls = []

    def plain_prev(b_args, extra):
        plain_calls.append(b_args["mod_segments"])
        return extra["original_block"](b_args)

    p_plain = accelerate._H3AccelBlockPatch(0, plain_prev, info, fast_wrap, {}, 8192)
    assert p_plain.models() == []
    assert p_plain.to(torch.device("cpu")) is p_plain
    p_plain.cleanup()
    p_plain(args, {"original_block": lambda a: None})
    assert plain_calls == [[(0, 2, 1), (2, 4, 2)]]

    # prev whose .to() returns a brand-new object: wrapper stores it and routes subsequent calls/lifecycles to it
    orig_prev = _FakeUpstreamLifecyclePatch(label="orig", replace_on_to=True)
    p_obj = accelerate._H3AccelBlockPatch(0, orig_prev, info, fast_wrap, {}, 8192)
    assert p_obj.models() == [orig_prev.submodel]
    assert p_obj.to(torch.device("cpu")) is p_obj
    moved_prev = p_obj._h3pro_accel_prev
    assert moved_prev is not orig_prev
    assert moved_prev.label == "orig@cpu"
    assert p_obj.models() == [orig_prev.submodel]
    p_obj(args, {"original_block": lambda a: None})
    assert orig_prev.calls == 0
    assert moved_prev.calls == 1
    p_obj.cleanup()
    assert orig_prev.cleanup_calls == 0
    assert moved_prev.cleanup_calls == 1


def test_fast_sampling_then_controlnet_then_off_and_respeed_keeps_original_unchanged(monkeypatch):
    FakeH3Video = _setup_accel_env(monkeypatch, n_blocks=2)
    base = _SharedPatchModelPatcher(FakeH3Video())
    upstream = _FakeUpstreamLifecyclePatch("base_upstream")
    base.set_model_patch_replace(upstream, "dit", "double_block", 0)

    fast1 = accelerate.apply_h3_acceleration(base, mode="auto")
    orig_accel_b0 = fast1.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 0)]
    orig_accel_b1 = fast1.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 1)]

    control = _FakeControlPatch("cn1", injection_layers=(0,))
    cn_model = control.apply(fast1)
    orig_cn_b0 = cn_model.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 0)]
    assert orig_cn_b0.previous is orig_accel_b0

    # ControlNet on top of Fast Sampling: info is still found and lifecycles reach the upstream patch below accel
    assert accelerate.get_acceleration_info(cn_model)["mode"] == "auto"
    assert cn_model.model_patches_models() == [control.model_patch, upstream.submodel]
    cn_model.model_patches_to(torch.device("cpu"))
    assert upstream.to_calls == [torch.device("cpu")]
    cn_model.model_patches_call_function("cleanup")
    assert upstream.cleanup_calls == 1

    # Turn off: removes nested accel on block 0 AND top-level accel on block 1 without mutating cn_model
    off = accelerate.apply_h3_acceleration(cn_model, mode="off (stock)")
    assert accelerate.get_acceleration_info(off) is None
    assert off.callbacks == {}
    assert "sampler_sample" not in off.wrappers
    assert "diffusion_model" in off.wrappers
    assert "optimized_attention_override" not in off.model_options["transformer_options"]
    off_dit = off.model_options["transformer_options"]["patches_replace"]["dit"]
    assert list(off_dit.keys()) == [("double_block", 0)]
    off_cn_b0 = off_dit[("double_block", 0)]
    assert off_cn_b0 is not orig_cn_b0
    assert off_cn_b0.control_patch is control
    assert off_cn_b0.previous is upstream

    # Original cn_model's patch objects are untouched
    cn_dit = cn_model.model_options["transformer_options"]["patches_replace"]["dit"]
    assert cn_dit[("double_block", 0)] is orig_cn_b0
    assert orig_cn_b0.previous is orig_accel_b0
    assert cn_dit[("double_block", 1)] is orig_accel_b1
    assert accelerate.get_acceleration_info(cn_model)["mode"] == "auto"

    # Calling the stripped ControlNet block runs upstream + stock original_block (not the removed accel patch)
    stock_calls = []
    off_cn_b0({"img": "x", "mod_segments": []}, {"original_block": lambda a: (stock_calls.append(a["img"]), a)[1]})
    assert stock_calls == ["x"]
    assert upstream.calls == 1

    # Re-apply another speed on cn_model: strips old nested auto accel cleanly and wraps copied ControlNet
    dense = accelerate.apply_h3_acceleration(cn_model, mode="dense int8")
    assert accelerate.get_acceleration_info(dense)["mode"] == "dense int8"
    assert "sampler_sample" not in dense.wrappers
    assert "diffusion_model" in dense.wrappers
    dense_dit = dense.model_options["transformer_options"]["patches_replace"]["dit"]
    dense_b0 = dense_dit[("double_block", 0)]
    assert isinstance(dense_b0, accelerate._H3AccelBlockPatch)
    assert dense_b0._h3pro_accel_prev is not orig_cn_b0
    assert dense_b0._h3pro_accel_prev.previous is upstream
    assert orig_cn_b0.previous is orig_accel_b0  # original cn_model still untouched
    assert dense.model_patches_models() == [control.model_patch, upstream.submodel]
    dense.model_patches_to(torch.bfloat16)
    assert control.to_calls[-1] == torch.bfloat16
    assert upstream.to_calls[-1] == torch.bfloat16
    dense.model_patches_call_function("cleanup")
    assert control.cleanup_calls == 2
    assert upstream.cleanup_calls == 2


def test_all_blocks_wrapped_by_controlnet_and_multi_level_previous_chains(monkeypatch):
    FakeH3Video = _setup_accel_env(monkeypatch, n_blocks=2)
    base = _SharedPatchModelPatcher(FakeH3Video())
    fast = accelerate.apply_h3_acceleration(base, mode="auto")
    orig_accel_b0 = fast.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 0)]
    orig_accel_b1 = fast.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 1)]

    # Every block wrapped by ControlNet -> no top-level accel patches remain at all
    cn1 = _FakeControlPatch("cn1", injection_layers=(0, 1))
    m1 = cn1.apply(fast)
    orig_cn1_b0 = m1.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 0)]
    orig_cn1_b1 = m1.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 1)]

    # Add a second ControlNet on block 0 -> two nested .previous hops to reach accel
    cn2 = _FakeControlPatch("cn2", injection_layers=(0,))
    m2 = cn2.apply(m1)
    orig_cn2_b0 = m2.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 0)]

    assert accelerate.get_acceleration_info(m1)["mode"] == "auto"
    assert accelerate.get_acceleration_info(m2)["mode"] == "auto"

    stripped, info = accelerate.strip_h3_acceleration(m2)
    assert info["mode"] == "auto"
    assert accelerate.get_acceleration_info(stripped) is None

    s_dit = stripped.model_options["transformer_options"]["patches_replace"]["dit"]
    s_cn2_b0 = s_dit[("double_block", 0)]
    s_cn1_b0 = s_cn2_b0.previous
    s_cn1_b1 = s_dit[("double_block", 1)]

    assert s_cn2_b0 is not orig_cn2_b0
    assert s_cn1_b0 is not orig_cn1_b0
    assert s_cn1_b0.previous is None
    assert s_cn1_b1 is not orig_cn1_b1
    assert s_cn1_b1.previous is None

    # Original chain objects on m1/m2 are completely untouched
    assert orig_cn2_b0.previous is orig_cn1_b0
    assert orig_cn1_b0.previous is orig_accel_b0
    assert orig_cn1_b1.previous is orig_accel_b1

    # Sibling ControlNet without acceleration in its chain is not copied when another block is stripped
    mixed = m1.clone()
    unrelated = _FakeControlBlockPatch(_FakeControlPatch("cn3"), 1, previous=None)
    mixed.set_model_patch_replace(unrelated, "dit", "double_block", 1)
    mixed_stripped, _ = accelerate.strip_h3_acceleration(mixed)
    assert mixed_stripped.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 1)] is unrelated

    # Cyclic .previous chain does not infinite-loop in get_acceleration_info or strip_h3_acceleration
    cyc_a = _FakeControlBlockPatch(_FakeControlPatch("ca"), 0, previous=None)
    cyc_b = _FakeControlBlockPatch(_FakeControlPatch("cb"), 0, previous=cyc_a)
    cyc_a.previous = cyc_b
    cyc_model = _SharedPatchModelPatcher(FakeH3Video())
    cyc_model.set_model_patch_replace(cyc_a, "dit", "double_block", 0)
    assert accelerate.get_acceleration_info(cyc_model) is None
    out_cyc, cyc_info = accelerate.strip_h3_acceleration(cyc_model)
    assert out_cyc is cyc_model and cyc_info is None
