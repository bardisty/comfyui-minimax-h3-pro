import hashlib
import sys
import types

import torch

from minimax_h3_pro import accelerate, encode, guides, llm_claude, nodes, refgen, viggle_hold


def test_h3_canvas_native_and_capped():
    assert nodes.h3_canvas(1920, 1080, 768) == (1344, 768)
    assert nodes.h3_canvas(1080, 1920, 768) == (768, 1344)
    assert nodes.h3_canvas(1000, 1000, 768) == (768, 768)
    # 21:9 exceeds 768x1344 area cap so both sides shrink to multiples of 32
    w, h = nodes.h3_canvas(2560, 1080, 768)
    assert w % 32 == 0 and h % 32 == 0
    assert w * h <= 768 * 1344 + 32 * 2000


def test_hires_presets_default_to_partial_denoise():
    hires = {k: v for k, v in nodes.PRESETS.items() if k.startswith("Hi-res pass")}
    assert all(0 < v["denoise"] < 1 for v in hires.values())
    euler = hires["Hi-res pass: Euler, 12 steps, denoise 0.3"]
    assert (euler["sampler"], euler["steps"], euler["lora"]) == ("euler", 12, False)


def test_ordered_refs_and_names():
    refs = {"picture_5": "e", "picture_2": "b", "picture_3": None, "picture_10": "j"}
    assert nodes._ref_names(refs) == ["picture_2", "picture_5", "picture_10"]
    assert nodes._ordered_refs(refs) == ["b", "e", "j"]
    assert nodes._ordered_refs(None) == []


def test_prompt_key_deterministic_and_sensitive():
    img_a = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
    img_b = torch.ones((1, 8, 8, 3), dtype=torch.float32)
    k1 = nodes._prompt_key("base", "idea", 124, img_a)
    k2 = nodes._prompt_key("base", "idea", 124, img_a.clone())
    k3 = nodes._prompt_key("base", "idea", 124, img_b)
    assert k1 == k2
    assert k1 != k3


def test_mask_to_latent_grid_static_and_temporal():
    # Static 1-frame mask with a bright bottom-right quadrant
    static = torch.zeros((1, 32, 32))
    static[0, 16:, 16:] = 1.0
    out = encode._mask_to_latent_grid(static, latent_t=7, lat_h=2, lat_w=2)
    assert out.shape == (1, 1, 7, 2, 2)
    assert float(out[0, 0, 0, 1, 1]) == 1.0
    assert float(out[0, 0, 0, 0, 0]) == 0.0

    # Temporal 22-frame mask (7 latent frames: [0], [1..4], [5..8], [9..12], [13..16], [17], [18..21])
    temporal = torch.zeros((22, 32, 32))
    temporal[17] = 0.75
    out_t = encode._mask_to_latent_grid(temporal, latent_t=7, lat_h=2, lat_w=2)
    assert out_t.shape == (1, 1, 7, 2, 2)
    assert float(out_t[0, 0, 5].min()) == 0.75
    assert float(out_t[0, 0, 4].max()) == 0.0


def test_rle_mod_segments():
    plain = [(0, 10, 0), (10, 20, 1)]
    assert accelerate._rle_mod_segments(plain) is plain

    row = torch.tensor([2, 2, 2, 5, 5, 1], dtype=torch.long)
    segs = [(0, 4, 0), (4, 10, row)]
    assert accelerate._rle_mod_segments(segs) == [(0, 4, 0), (4, 7, 2), (7, 9, 5), (9, 10, 1)]

    # Exceeding max_runs leaves the tensor entry uncompressed
    alternating = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
    segs_many = [(0, 6, alternating)]
    assert accelerate._rle_mod_segments(segs_many, max_runs=3) is segs_many


def test_sigma_start_for_schedule():
    # Hi-res / refine schedule starts below 0.96 -> sparse on every step
    assert accelerate._sigma_start_for_schedule(None, torch.tensor([0.45, 0.3, 0.15, 0.0])) == 1.0
    # 10-step full schedule with 0.2 dense fraction -> skips first 2 steps
    sigmas = torch.linspace(1.0, 0.0, 11)
    start = accelerate._sigma_start_for_schedule(None, sigmas)
    assert abs(start - (float(sigmas[2]) + 1e-4)) < 1e-6


def test_color_score_and_retone():
    # Pure monochrome gradient
    gray = torch.linspace(0.05, 0.95, 64 * 64).reshape(1, 64, 64, 1).expand(1, 64, 64, 3).clone()
    assert refgen._color_score(gray) < refgen.MAX_TONED_SCORE

    # Sepia print (warm brown shadows to cream highlights)
    sepia = torch.stack([gray[..., 0] * 1.0, gray[..., 0] * 0.85, gray[..., 0] * 0.65], dim=-1)
    assert refgen._color_score(sepia) < refgen.MAX_TONED_SCORE

    # Colorful image (distinct hues at the same brightness bin)
    colorful = torch.zeros((1, 64, 64, 3))
    colorful[:, :32, :, :] = torch.tensor([0.9, 0.45, 0.2])  # luma ~0.528
    colorful[:, 32:, :, :] = torch.tensor([0.2, 0.59, 0.85])  # luma ~0.526
    assert refgen._color_score(colorful) >= refgen.MAX_TONED_SCORE

    tint = refgen._photo_tint(sepia)
    retoned = refgen._retone(colorful, tint)
    assert float(retoned.min()) >= 0.0 and float(retoned.max()) <= 1.0
    assert refgen._color_score(retoned) < refgen.MAX_TONED_SCORE


def test_viggle_frame_latent_mapping():
    assert viggle_hold._frames_to_latents(5) == 2
    assert viggle_hold._frames_to_latents(22) == 7
    assert viggle_hold._frames_to_latents(124) == 37
    assert [viggle_hold._frame_at_latent(k) for k in range(7)] == [0, 1, 5, 9, 13, 17, 18]


def test_llm_claude_fit_and_client_cache(tmp_path, monkeypatch):
    w, h = llm_claude._fit(6000, 4000)
    assert max(w, h) <= llm_claude.LONG_SIDE
    assert (-(-w // 28)) * (-(-h // 28)) <= llm_claude.MAX_PATCHES

    created = []

    class _FakeClient:
        def __init__(self, api_key=None):
            self.api_key = api_key
            created.append(api_key)

    fake_anthropic = types.ModuleType("anthropic")
    fake_anthropic.Anthropic = _FakeClient
    monkeypatch.setitem(sys.modules, "anthropic", fake_anthropic)
    monkeypatch.setattr(llm_claude, "_CLIENT_CACHE", (None, None))

    key_path = tmp_path / "anthropic_api_key.txt"
    monkeypatch.setattr(llm_claude, "key_file", lambda: str(key_path))

    # Without key file: uses default client and caches it
    c1 = llm_claude._client()
    c2 = llm_claude._client()
    assert c1 is c2 and c1.api_key is None

    # Adding key file rebuilds client
    key_path.write_text("file-key-1\n", encoding="utf-8")
    c3 = llm_claude._client()
    assert c3 is not c1 and c3.api_key == "file-key-1"
    assert llm_claude._client() is c3
    assert created == [None, "file-key-1"]


def test_guides_read_verified(tmp_path):
    p = tmp_path / "prompt.txt"
    content = b"verified guide text"
    digest = hashlib.sha256(content).hexdigest()
    assert guides._read_verified(str(p), digest) is None

    p.write_bytes(content)
    assert guides._read_verified(str(p), digest) == "verified guide text"
    assert guides._read_verified(str(p), "0" * 64) is None


def _sparse_module(monkeypatch, cls):
    mod = types.ModuleType("comfy_extras.nodes_sparse_attention")
    mod.SparseAttnPatch = cls
    mod.h3_eligible = "h3_eligible"
    mod.PRODUCER_CHUNK = 4096
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_sparse_attention", mod)


def test_new_sparse_patch_passes_spark_attn_only_when_comfyui_takes_it(monkeypatch):
    class WithSpark:
        def __init__(self, tau, topk_ratio, vsa, spark_attn, sigma_start, sigma_end, min_tokens, dense_blocks,
                     sink_conditioning, extra_tokens, verbose):
            self.spark_attn, self.sigma_start = spark_attn, sigma_start

        def sol_attn_chunked(self):
            pass

    class WithoutSpark:
        def __init__(self, tau, topk_ratio, vsa, sigma_start, sigma_end, min_tokens, dense_blocks,
                     sink_conditioning, extra_tokens, verbose):
            self.sigma_start = sigma_start

        def sol_attn_chunked(self):
            pass

    _sparse_module(monkeypatch, WithSpark)
    patch, eligible, chunk = accelerate._new_sparse_patch(0.5)
    assert patch.spark_attn is False and patch.sigma_start == 0.5
    assert (eligible, chunk) == ("h3_eligible", 4096)
    _sparse_module(monkeypatch, WithoutSpark)
    assert accelerate._new_sparse_patch(0.5)[0].sigma_start == 0.5


def test_new_sparse_patch_warns_when_comfyui_cannot_build_one(monkeypatch, caplog):
    class NewArgument:
        def __init__(self, tau, topk_ratio, vsa, sigma_start, sigma_end, min_tokens, dense_blocks,
                     sink_conditioning, extra_tokens, verbose, required_later):
            pass

        def sol_attn_chunked(self):
            pass

    class BeforeChunked:  # ComfyUI before v0.47: the constructor works, but there is no chunked producer
        def __init__(self, tau, topk_ratio, vsa, sigma_start, sigma_end, min_tokens, dense_blocks,
                     sink_conditioning, extra_tokens, verbose):
            pass

    _sparse_module(monkeypatch, NewArgument)
    with caplog.at_level("WARNING"):
        assert accelerate._new_sparse_patch(0.5) is None
    assert "runs as dense int8" in caplog.text
    caplog.clear()
    _sparse_module(monkeypatch, BeforeChunked)
    with caplog.at_level("WARNING"):
        assert accelerate._new_sparse_patch(0.5) is None
    assert "sol_attn_chunked" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert accelerate._new_sparse_patch(0.5, warn=False) is None
    assert caplog.text == ""


def test_describe_acceleration_reports_only_the_sparse_attention_it_can_apply(monkeypatch):
    class Patch:
        def __init__(self, tau, topk_ratio, vsa, spark_attn, sigma_start, sigma_end, min_tokens, dense_blocks,
                     sink_conditioning, extra_tokens, verbose):
            pass

        def sol_attn_chunked(self):
            pass

    class Kitchen:
        available = True

        def sol_attn_chunked(self):
            pass

        def sol_attn_is_available(self, device=None):
            return self.available

    kitchen = Kitchen()
    model = types.SimpleNamespace(model_options={}, load_device=torch.device("cuda:0"))
    monkeypatch.setattr(accelerate, "_kitchen", lambda: kitchen)
    monkeypatch.setattr(accelerate, "_dense_int8_attention", lambda: "int8")
    _sparse_module(monkeypatch, Patch)
    assert accelerate.describe_acceleration(model, "auto") == ", fast (INT8 + Sol-Attn)"
    assert accelerate.describe_acceleration(model, "dense int8") == ", fast (INT8)"
    kitchen.available = False  # no compiled kernel for this GPU
    assert accelerate.describe_acceleration(model, "auto") == ", fast (INT8)"
    kitchen.available = True
    _sparse_module(monkeypatch, object)  # a ComfyUI whose patch can't be built
    assert accelerate.describe_acceleration(model, "auto") == ", fast (INT8)"


def test_hires_pass_disabled_skips_lazy_inputs_and_blocks_downstream(monkeypatch):
    cls = nodes.H3ProHiResPass
    assert cls.check_lazy_status(enabled=False, positive=None, vae=None, samples=None,
                                 first_frame=None, last_frame=None) == []
    assert cls.check_lazy_status(enabled=True, positive=None, vae=None, samples=None) == [
        "positive", "vae", "samples"
    ]
    assert cls.check_lazy_status(enabled=True, positive="p", vae="v", samples="s", first_frame=None) == [
        "first_frame"
    ]
    assert cls.check_lazy_status(enabled=True, positive="p", vae="v", samples="s",
                                 first_frame="f", last_frame="l") == []

    sentinel = object()
    monkeypatch.setattr(nodes, "ExecutionBlocker", lambda msg: ("blocked", msg))
    monkeypatch.setattr(nodes.io, "NodeOutput", lambda *args, **kw: (args, kw))
    monkeypatch.setattr(nodes.ui, "PreviewText", lambda txt: ("preview", txt))
    args, kw = cls.execute(positive=sentinel, vae=sentinel, samples=sentinel, enabled=False)
    assert args == (("blocked", None), ("blocked", None))
    assert kw == {"ui": ("preview", "hi-res pass is off")}
