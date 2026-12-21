"""Remake Chunked Sampler with an intermediate device that isn't the CPU, as under --gpu-only: CFGGuider.sample
concatenates a nested latent's tensors before it moves them (comfy/samplers.py, comfy/utils.pack_latents)."""
import sys
import types

import pytest
import torch

from minimax_h3_pro import remake


@pytest.mark.parametrize("dev_name", ["cpu", "meta"])
def test_remake_window_latents_share_a_device(monkeypatch, dev_name):
    # under --gpu-only, VAE.encode returns on the GPU; torch's meta device stands in for it
    dev = torch.device(dev_name)
    seen = []

    class FakeModel:
        def clone(self):
            return self

        def add_wrapper_with_key(self, *a, **k):
            pass

    class FakeClip:
        def tokenize(self, s):
            return {"qwen3vl_32b": [[(len(s), 1.0)]]}

        def encode_from_tokens_scheduled(self, toks):
            return [[torch.zeros(1, 2, 4), {}]]

    class FakeVAE:  # like comfy.sd.VAE: results on output_device
        def encode(self, frames):
            t = 1 if frames.shape[0] == 1 else remake.frames_to_latents(int(frames.shape[0]))
            return torch.zeros(1, 24, t, 30, 30, device=dev)

        def decode(self, z):
            return torch.zeros(1, 209, 32, 32, 3)

    class FakeAudioVAE:
        def encode(self, wav):
            return torch.zeros(1, 32, 2, 207, device=dev)

    class FakeNested:
        is_nested = True

        def __init__(self, tensors):
            self._t = tuple(tensors)

        def unbind(self):
            return self._t

    class FakeGuider:
        def __init__(self, m):
            pass

        def set_conds(self, c):
            pass

        def sample(self, noise, latent_image, sampler, sigmas, **kw):
            # CFGGuider.sample's first step on a nested latent (comfy/samplers.py:1298-1300, comfy/utils.py:1445-1453)
            seen.append([str(t.device) for t in latent_image.unbind()])
            torch.cat([t.reshape(t.shape[0], 1, -1) for t in latent_image.unbind()], dim=-1)
            return latent_image

    monkeypatch.setattr(remake, "_CACHE", remake.collections.OrderedDict())
    monkeypatch.setattr(remake.refgen, "_encode_views_shared_prefix", lambda *a, **k: None)
    monkeypatch.setattr(remake.comfy.model_management, "intermediate_device", lambda: dev)
    monkeypatch.setattr(remake.comfy.nested_tensor, "NestedTensor", FakeNested)
    monkeypatch.setattr(remake.comfy.sample, "fix_empty_latent_channels", lambda m, s: s)
    monkeypatch.setattr(remake.comfy.utils, "ProgressBar", lambda n: types.SimpleNamespace(update=lambda _: None))
    monkeypatch.setattr(remake.node_helpers, "conditioning_set_values", lambda c, v: c)
    monkeypatch.setattr(remake.io, "NodeOutput", lambda *a, **k: (a, k))
    monkeypatch.setattr(remake.ui, "PreviewText", lambda t: t)
    monkeypatch.setattr(remake, "_resize", lambda img, w, h, m="lanczos": img)
    monkeypatch.setattr(remake, "_stretch", lambda img, w, h: img)
    monkeypatch.setitem(sys.modules, "comfy.audio", types.ModuleType("comfy.audio"))
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_custom_sampler", types.SimpleNamespace(Guider_Basic=FakeGuider))
    monkeypatch.setitem(sys.modules, "latent_preview", types.SimpleNamespace(prepare_callback=lambda *a, **k: None))

    source = torch.zeros(209, 32, 32, 3)
    ref1 = torch.zeros(1, 32, 32, 3)
    sigmas = torch.tensor(remake.SCHEDULES["swap"])
    remake.RemakeHoldSampler.execute(FakeModel(), FakeClip(), FakeVAE(), FakeAudioVAE(), source, "p", ref1, "", 480,
                                     124, 39, 17, 0.9, object(), sigmas, 42, 0, 0)
    assert seen == [[dev_name, dev_name]] * len(seen) and seen
