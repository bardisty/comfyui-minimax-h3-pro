"""Sample a tiny random H3 model with and without Fast Sampling and compare them, using a real ComfyUI.

tests/ checks accelerate.py against stand-ins for ComfyUI, so it can't notice ComfyUI changing its H3 blocks. This runs
ComfyUI's own model class, loader and sampler on random weights, and fails when
  1. Fast Sampling's prediction differs from stock's at any step
  2. a fast path silently fell back (accelerate.py looks ComfyUI's internals up by name, and a renamed one only turns
     the speedup off)
  3. an error planted in Fast Sampling goes unnoticed, which would make 1 worthless

usage: python check_fast_sampling.py --comfyui PATH --pack-dir PATH [--device cuda] [ComfyUI's own flags]

CI runs it on the CPU. Before a release, also run it on a GPU, where INT8 attention, Sol-Attn and the fused kernels run,
and once more with --novram --async-offload 1, where every weight is offloaded through a single stream.
"""
import argparse
import math
import sys
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--comfyui", required=True, help="a ComfyUI checkout; run this with the Python it uses")
ap.add_argument("--pack-dir", required=True)
ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
args, comfy_flags = ap.parse_known_args()
CUDA = args.device == "cuda"
OFFLOADED = "--novram" in comfy_flags

# ComfyUI reads its flags from sys.argv while it is imported
sys.argv = [sys.argv[0], *comfy_flags, *([] if CUDA else ["--cpu"])]
sys.path[:0] = [str(Path(args.comfyui).resolve()), str(Path(args.pack_dir).resolve())]
import comfy.options

comfy.options.enable_args_parsing()

import torch

import comfy.model_management
import comfy.model_patcher
import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import comfy.sd
import comfy.supported_models
from comfyui_version import __version__

from minimax_h3_pro import accelerate

LAYERS, HIDDEN, HEADS, TEXT = 2, 256, 2, 64
SIGMAS = torch.tensor([1.0, 0.9, 0.5, 0.0])  # auto runs the first step dense and the rest sparse
# Largest relative error of a prediction. The cases run in float32, where the two do the same math on the CPU and only
# INT8 attention's rounding is left on a GPU (about 1e-3). bf16 alone rounds stock's prediction off by 7e-3, which would
# hide small mistakes, so only the long clip uses it: Sol-Attn, itself an approximation (about 5e-2), needs it.
TOLERANCE = 2e-3 if CUDA else 1e-5
BF16_TOLERANCE, SPARSE_TOLERANCE = 1e-2, 0.1

counts = Counter()
fails = []


def fail(message):
    fails.append(message)
    print("FAIL:", message, flush=True)


def count(owner, name, key):
    real = getattr(owner, name)

    def counted(*a, **k):
        out = real(*a, **k)
        counts[key(a, out)] += 1
        return out

    setattr(owner, name, counted)


def build(image=False, dtype=torch.float32):
    torch.manual_seed(0)
    config = {"image_model": "minimax_h3", "hidden_size": HIDDEN, "num_layers": LAYERS, "token_refiner_num_layers": 1,
              "num_attention_heads": HEADS, "attention_head_dim": 128, "ffn_hidden_size": 512, "text_dim": TEXT,
              "timestep_input_dim": 32, "time_embed_hidden_size": 64, "time_embed_dim": 64, "dtype": dtype}
    if image:
        config.update(image_model="minimax_h3_image", pdd_sigmas=[1.0, 0.0])
    kind = comfy.supported_models.MiniMaxH3Image if image else comfy.supported_models.MiniMaxH3
    model = kind(config).get_model({}, device="cpu")
    for name, p in model.diffusion_model.named_parameters():
        # norms near 1 and modulation large enough that every shift, scale and gate shows in the output
        p.copy_(1 + 0.1 * torch.randn_like(p) if "norm" in name else torch.randn_like(p) * (0.3 if "adaln" in name else 0.05))
    model.diffusion_model.rope.inv_freq.copy_(1.0 / 10000 ** (torch.arange(16) / 16))
    return comfy.model_patcher.CoreModelPatcher(model, load_device=comfy.model_management.get_torch_device(),
                                                offload_device=torch.device("cpu"))


def with_lora(patcher, bypass):
    """A LoRA on every block's linears: merged into the weights, or run beside them (ComfyUI's bypass mode)."""
    torch.manual_seed(1)
    lora = {}
    for i, block in enumerate(patcher.model.diffusion_model.blocks):
        for name in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
            rows, cols = block.get_submodule(name).weight.shape
            key = "diffusion_model.blocks.%d.%s" % (i, name)
            lora[key + ".lora_down.weight"] = torch.randn(4, cols) * 0.05
            lora[key + ".lora_up.weight"] = torch.randn(rows, 4) * 0.05
    load = comfy.sd.load_bypass_lora_for_models if bypass else comfy.sd.load_lora_for_models
    return load(patcher, None, lora, 1.0, 0.0)[0]


def predictions(patcher, frames=8, lock=False, soft=False, refs=False, image=False):
    """What the model predicted at each step of a short Euler run."""
    g = torch.Generator().manual_seed(2)
    cond = {}
    if image:
        latent, mask = torch.zeros(1, 24, 1, 64, 64), None
    else:
        video, audio = torch.zeros(1, 24, frames, 32, 48), torch.zeros(1, 32, 2, 20)
        latent, mask = comfy.nested_tensor.NestedTensor((video, audio)), None
        if lock or soft:
            # Fast Sampling merges a mask's equal neighbors into runs, unless there are too many, as in noise
            vm, am = torch.ones(1, 1, frames, 32, 48), torch.ones(1, 1, 2, 20)
            vm[:, :, 0] = torch.rand(32, 48, generator=g) if soft else 0.0
            am[..., :4] = torch.tensor([0.0, 0.25, 0.5, 0.75])
            mask = comfy.nested_tensor.NestedTensor((vm, am))
        if refs:
            cond["minimax_keyframes"] = [{"resolved_frame_index": 0, "latent": torch.randn(1, 24, 1, 32, 48, generator=g)}]
            cond["minimax_token_tags"] = torch.tensor([1] * 8 + [0] * 6 + [1] * 6)
    if refs:
        cond["minimax_refs"] = [{"kind": "image", "latent_h": 16, "latent_w": 24,
                                 "latent": torch.randn(1, 24, 1, 16, 24, generator=g)}]
    positive = [[torch.randn(1, 20, TEXT, generator=g), cond]]
    seen = []

    def keep(_module, _inputs, out):
        seen.append([t.detach().float().cpu() for t in (out if isinstance(out, (list, tuple)) else [out])])

    hook = patcher.model.diffusion_model.register_forward_hook(keep)
    counts.clear()
    try:
        comfy.sample.sample_custom(patcher, comfy.sample.prepare_noise(latent, 3), 1.0, comfy.samplers.ksampler("euler"),
                                   SIGMAS, positive, [], latent, noise_mask=mask, disable_pbar=True, seed=3)
    finally:
        hook.remove()
    return seen


def error(stock, fast):
    if len(stock) != len(fast):
        return float("inf")
    pairs = [(a, b) for s, f in zip(stock, fast) for a, b in zip(s, f)]
    errors = [float((a - b).norm() / a.norm()) for a, b in pairs]
    return max(errors) if all(map(math.isfinite, errors)) else float("inf")


def main():
    # which paths Fast Sampling took
    count(accelerate._H3AccelBlockPatch, "__call__", lambda a, out: "blocks")
    count(accelerate, "_can_chunk_dense_attn", lambda a, out: "chunked" if out else "not chunked")
    count(accelerate, "_linear_call", lambda a, out: "recast" if a[1] is None else "hoisted")
    count(accelerate, "_unwrap_bypass_loras", lambda a, out: "bypass lost" if out is None else "bypass")
    sparse = False
    if CUDA:
        from comfy_extras.nodes_sparse_attention import SparseAttnPatch
        import comfy_kitchen
        sparse = hasattr(SparseAttnPatch, "sol_attn_chunked") and comfy_kitchen.sol_attn_is_available(
            comfy.model_management.get_torch_device())
        if sparse:
            count(SparseAttnPatch, "sol_attn_chunked", lambda a, out: "sparse")

    video, picture = build(), build(image=True)
    print("ComfyUI %s, torch %s, %s%s" % (__version__, torch.__version__, args.device, " ".join(["", *comfy_flags])))
    cases = [
        ("text to video", video, {}),
        ("locked first frame", video, {"lock": True}),
        ("soft mask", video, {"soft": True}),
        ("keyframe and reference", video, {"refs": True}),
        ("merged LoRA", with_lora(video, bypass=False), {}),
        ("bypass LoRA", with_lora(video, bypass=True), {}),
        ("H3-Image", picture, {"image": True}),
        ("H3-Image with a reference", picture, {"image": True, "refs": True}),
    ]
    if CUDA:
        cases.append(("long clip in bf16", build(dtype=torch.bfloat16), {"frames": 40}))  # past MIN_SPARSE_TOKENS

    for name, model, how in cases:
        stock = predictions(model, **how)
        off = accelerate.apply_h3_acceleration(accelerate.apply_h3_acceleration(model), mode="off (stock)")
        if error(stock, predictions(off, **how)) or counts:
            fail("%s: off (stock) doesn't leave the stock model behind" % name)
        for mode in (("dense int8", "auto") if CUDA else ("auto",)):  # the same code without a GPU
            for chunk in (256, accelerate.CHUNK_SIZE):
                fast = predictions(accelerate.apply_h3_acceleration(model, mode=mode, chunk_size=chunk), **how)
                long = "frames" in how
                expect_sparse = sparse and mode == "auto" and long
                worst = error(stock, fast)
                label = "%s, %s, chunks of %d" % (name, mode, chunk)
                print("%-55s error %.1e  %s" % (label, worst, dict(sorted(counts.items()))))
                if worst > (SPARSE_TOLERANCE if expect_sparse else BF16_TOLERANCE if long else TOLERANCE):
                    fail("%s: predictions differ from stock by %.1e" % (label, worst))
                if counts["blocks"] != LAYERS * (len(SIGMAS) - 1):
                    fail("%s: ran %d blocks, not every block at every step" % (label, counts["blocks"]))
                if counts["not chunked"]:
                    fail("%s: attention fell back to the block's own forward" % label)
                if counts["recast"] and not OFFLOADED:
                    fail("%s: weights are cast again for every chunk" % label)
                if counts["bypass lost"] or (name == "bypass LoRA" and not counts["bypass"]):
                    fail("%s: the bypass LoRA wasn't recognized" % label)
                if bool(counts["sparse"]) != expect_sparse:
                    fail("%s: Sol-Attn %s" % (label, "didn't run" if expect_sparse else "ran on a short clip"))

    # an error in the chunks after the first one, which only chunk loops can have
    stock, mod_chunk = predictions(video), accelerate._mod_chunk
    accelerate._mod_chunk = lambda x, c0, *a, **k: mod_chunk(x, c0, *a, **k) * (1.02 if c0 else 1)
    planted = error(stock, predictions(accelerate.apply_h3_acceleration(video, mode="dense int8", chunk_size=256)))
    accelerate._mod_chunk = mod_chunk
    print("%-55s error %.1e" % ("planted error", planted))
    if planted <= TOLERANCE:
        fail("a planted error of 2%% in every chunk after the first stays under the tolerance (%.1e)" % planted)

    if fails:
        print("%d problem(s)" % len(fails))
        sys.exit(1)
    print("Fast Sampling matches stock.")


if __name__ == "__main__":
    with torch.no_grad():
        main()
