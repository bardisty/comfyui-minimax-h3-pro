import hashlib
import sys
import types

import torch

from minimax_h3_pro import accelerate, encode, guides, image_prompt, llm_claude, nodes, ref_ir, refgen, remake, remake_prompt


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
    euler = hires["Hi-res pass: Euler, 12 steps"]
    assert (euler["sampler"], euler["steps"], euler["lora"]) == ("euler", 12, False)
    # the denoise widget can override the preset's, so a name that states one can contradict the node
    assert not any("denoise" in name for name in nodes.PRESETS)


def test_prompt_writers_stop_when_off():
    local = nodes.PROVIDERS[1]
    # on: a local writer asks for its llm; off: it asks for nothing, so no model loads and the run stops here
    assert nodes.H3ProContextIR.check_lazy_status(provider=local, idea="a scene", llm=None) == ["llm"]
    assert nodes.H3ProContextIR.check_lazy_status(provider=local, idea="a scene", llm=None, enabled=False) == []
    assert remake_prompt.RemakePrompt.check_lazy_status(provider=local, idea="a swap", llm=None) == ["llm"]
    assert remake_prompt.RemakePrompt.check_lazy_status(provider=local, idea="a swap", llm=None,
                                                        enabled=False) == []
    # a bypassed loader leaves llm unconnected: nothing is asked for, so execute stops with NO_LLM, which says to
    # un-bypass it, instead of ComfyUI's "needs input llm"
    assert nodes.H3ProContextIR.check_lazy_status(provider=local, idea="a scene") == []
    assert remake_prompt.RemakePrompt.check_lazy_status(provider=local, idea="a swap") == []
    assert image_prompt.H3ProImagePrompt.check_lazy_status(provider=local) == []
    assert image_prompt.H3ProImagePrompt.check_lazy_status(provider=local, llm=None) == ["llm"]
    # off returns before reading any input, so the inputs can be anything
    nodes.ui.PreviewText.reset_mock()
    nodes.H3ProContextIR.execute(*([None] * 14), enabled=False)
    nodes.ui.PreviewText.assert_called_with(nodes.WRITER_OFF)
    remake_prompt.ui.PreviewText.reset_mock()
    remake_prompt.RemakePrompt.execute(*([None] * 13), enabled=False)
    remake_prompt.ui.PreviewText.assert_called_with(nodes.WRITER_OFF)


def test_progress_text_never_fails_a_run(monkeypatch):
    from minimax_h3_pro import progress

    class Node:
        hidden = types.SimpleNamespace(unique_id="7")

    progress.say(object(), "no node id: nothing to send")
    monkeypatch.setitem(sys.modules, "server", None)   # no server to import, as in a test or a broken install
    progress.say(Node, "nowhere to send it")
    sent = []
    instance = types.SimpleNamespace(send_sync=lambda event, data, sid=None: sent.append((event, data, sid)))
    monkeypatch.setitem(sys.modules, "server", types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=instance)))
    # a prompt queued over the API has no browser to show it in, and must not reach every other browser
    progress.say(Node, "window 2 of 3: rendering frames 85-208")
    assert sent == []
    instance.client_id = "browser-a"
    progress.say(Node, "window 2 of 3: rendering frames 85-208")
    assert sent == [(progress.EVENT, {"node": "7", "text": "window 2 of 3: rendering frames 85-208"}, "browser-a")]


def test_progress_text_names_its_run_and_goes_to_its_browser(monkeypatch):
    from minimax_h3_pro import progress

    class Node:
        hidden = types.SimpleNamespace(unique_id="28", extra_pnginfo={"workflow": {"id": "wf-07", "nodes": []}})

    sent = []
    instance = types.SimpleNamespace(send_sync=lambda event, data, sid=None: sent.append((event, data, sid)),
                                     last_prompt_id="prompt-1", client_id="browser-a")
    monkeypatch.setitem(sys.modules, "server", types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=instance)))
    progress.say(Node, "decoding the shot (video VAE)")
    assert sent == [(progress.EVENT, {"node": "28", "text": "decoding the shot (video VAE)", "prompt_id": "prompt-1",
                                      "workflow_id": "wf-07"}, "browser-a")]
    for odd in (None, "x", {"workflow": None}, {"workflow": {"id": 7}}, {"workflow": {"id": ""}}):
        assert progress._workflow_id(odd) is None



def test_remake_prompt_announces_only_the_windows_claude_writes():
    jobs = [{"key": k} for k in ("a", "b", "c")]
    cached = {"b": ("fields", "note")}
    recall = cached.get
    assert remake_prompt.writing_stage(jobs, True, recall) == "writing 2 window prompts with Claude"
    cached.update(a=("f", "n"))
    assert remake_prompt.writing_stage(jobs, True, recall) == "writing 1 window prompt with Claude"
    cached.update(c=("f", "n"))
    assert remake_prompt.writing_stage(jobs, True, recall) is None   # all cached: no stage flashes by
    # the local LLM names each window as it writes it ("writing window 1 of 3 ..."), so it gets no count first
    assert remake_prompt.writing_stage(jobs, False, recall) is None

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


def test_context_ir_cache_goes_stale_when_the_writer_changes(tmp_path, monkeypatch):
    from minimax_h3_pro import context_ir
    calls = []

    def write_ir(system, user, images, model, effort, schema=None):
        calls.append(system)
        return ({"integrated_multimodal_description": "[Shot 1] A baker lifts a tray of bread.",
                 "overall_soundscape": "Oven hum.", "non_diegetic_music": "N/A"}, "claude usage")

    monkeypatch.setattr(llm_claude, "write_ir", write_ir)
    monkeypatch.setattr(guides, "load", lambda name: "guide text")
    monkeypatch.setattr(nodes, "_prompt_dir", lambda: str(tmp_path))
    monkeypatch.setattr(nodes, "_PROMPTS", {})

    def run():
        nodes.H3ProContextIR.execute("a baker at dawn", 1280, 768, 124, nodes.PROVIDERS[0], "claude-opus-5-5",
                                     "medium", "auto", "", "auto", "auto", "", True, 7)

    run()
    run()
    assert len(calls) == 1  # same request: reused from the cache
    monkeypatch.setattr(context_ir, "RULES", context_ir.RULES + "\nA new rule.")
    run()
    assert len(calls) == 2  # the writer's rules changed, so the cached prompt is stale


class _Nested:
    is_nested = True

    def __init__(self, tensors):
        self.tensors = tuple(tensors)


def test_with_masks_keeps_a_regional_strength_mask(monkeypatch):
    monkeypatch.setattr(nodes.comfy.nested_tensor, "NestedTensor", _Nested)
    video = torch.zeros(1, 24, 3, 4, 4)
    audio = torch.zeros(1, 32, 2, 10)
    region = torch.zeros(1, 1, 3, 4, 4)
    region[..., 1:3, 1:3] = 0.5
    latent = {"samples": _Nested((video, audio)), "noise_mask": _Nested((region, torch.zeros_like(audio)))}
    lock = torch.ones(1, 24, 1, 4, 4)

    out = nodes._with_masks(latent, video, audio, lock, True)
    vmask, amask = out["noise_mask"].tensors
    assert torch.equal(vmask[:, :, 1:], region[:, :, 1:])  # the region survives
    assert float(vmask[:, :, 0].abs().sum()) == 0.0          # and frame 0 is locked inside it
    assert float(amask.abs().sum()) == 0.0
    assert float(region[:, :, 0].sum()) > 0                  # the caller's mask isn't changed in place

    out = nodes._with_masks(latent, video, audio, None, False)
    assert torch.equal(out["noise_mask"].tensors[0], region)  # nothing locked or frozen: the region still applies

    other = {"samples": latent["samples"], "noise_mask": _Nested((torch.zeros(1, 1, 3, 2, 2), audio))}
    out = nodes._with_masks(other, video, audio, None, False)
    assert "noise_mask" not in out  # a mask at another size can't apply

    per_channel = region.expand(1, 24, 3, 4, 4).clone()  # e.g. ones_like(video) from another pack's node
    out = nodes._with_masks({"samples": latent["samples"], "noise_mask": _Nested((per_channel, audio))},
                            video, audio, lock, True)
    vmask = out["noise_mask"].tensors[0]
    assert vmask.shape == (1, 24, 3, 4, 4) and float(vmask[:, :, 0].abs().sum()) == 0.0
    assert torch.equal(vmask[:, :, 1:], per_channel[:, :, 1:])

    out = nodes._with_masks({"samples": latent["samples"], "noise_mask": region}, video, audio, None, True)
    assert torch.equal(out["noise_mask"].tensors[0], region)  # a plain video mask is kept too

    batched = {"samples": latent["samples"], "noise_mask": _Nested((torch.zeros(2, 1, 3, 4, 4), audio))}
    assert "noise_mask" not in nodes._with_masks(batched, video, audio, None, False)  # batch 2 can't fit batch 1

    # not strength masks: Frames to AV Latent's all-ones mask, and an earlier pass's frame-0 lock
    ones = {"samples": latent["samples"], "noise_mask": _Nested((torch.ones(1, 1, 3, 4, 4), audio))}
    assert "noise_mask" not in nodes._with_masks(ones, video, audio, None, False)
    pass1_lock = torch.ones(1, 1, 3, 4, 4)
    pass1_lock[:, :, 0] = 0
    out = nodes._with_masks({"samples": latent["samples"], "noise_mask": _Nested((pass1_lock, audio))},
                            video, audio, None, True)
    assert float(out["noise_mask"].tensors[0][:, :, 0].min()) == 1.0  # lock_first_frame off frees frame 0 again

    opening = torch.ones(1, 1, 3, 4, 4)
    opening[:, :, 0, :, :2] = 0  # keep the subject on the opening frame, refine everything else
    out = nodes._with_masks({"samples": latent["samples"], "noise_mask": _Nested((opening, audio))},
                            video, audio, None, True)
    assert torch.equal(out["noise_mask"].tensors[0], opening)
    partial = torch.ones(1, 1, 3, 4, 4)
    partial[:, :, 0] = 0.5  # the whole opening frame at half strength
    out = nodes._with_masks({"samples": latent["samples"], "noise_mask": _Nested((partial, audio))},
                            video, audio, None, True)
    assert torch.equal(out["noise_mask"].tensors[0], partial)


def test_hires_pass_reports_a_kept_strength_mask(monkeypatch):
    monkeypatch.setattr(nodes.comfy.nested_tensor, "NestedTensor", _Nested)
    monkeypatch.setattr(nodes.io, "NodeOutput", lambda *args, **kw: (args, kw))
    monkeypatch.setattr(nodes.ui, "PreviewText", lambda txt: txt)
    video, audio = torch.zeros(1, 24, 3, 4, 4), torch.zeros(1, 32, 2, 10)
    positive = [[torch.zeros(1), {}]]

    def report(mask):
        latent = {"samples": _Nested((video, audio)), "noise_mask": _Nested((mask, torch.zeros_like(audio)))}
        args, kw = nodes.H3ProHiResPass.execute(positive=positive, vae=None, samples=latent, lock_first_frame=False)
        return kw["ui"]

    region = torch.zeros(1, 1, 3, 4, 4)
    region[:, :, 2] = 0.6  # a regional edit that starts later in the clip: frame 0 is kept
    text = report(region)
    assert text.startswith("64x64, first frame as the strength mask has it, audio frozen")
    assert "kept the latent's own strength mask" in text
    pass1_lock = torch.ones(1, 1, 3, 4, 4)
    pass1_lock[:, :, 0] = 0
    text = report(pass1_lock)
    assert text.startswith("64x64, first frame free") and "strength mask" not in text


def test_ref2va_and_h3_image_caches_go_stale_too(tmp_path, monkeypatch):
    from minimax_h3_pro import image_prompt, ref_ir
    calls = []
    ref_fields = {"subject_definitions": "<Picture 2> is a woman (S1).",
                  "summary": "[keyframe completion + reference generation] A woman turns.",
                  "retention_analysis": "<Picture 2>: her face.", "detailed_description": "She turns to the camera.",
                  "overall_soundscape": "Wind.", "non_diegetic_music": "N/A"}

    def write_ir(system, user, images, model, effort, schema=None):
        calls.append(system)
        if schema is not None and "expanded_caption" in schema["properties"]:
            return {"expanded_caption": "A red door in a white wall.", "aspect_ratio": "1:1"}, "claude usage"
        return dict(ref_fields), "claude usage"

    monkeypatch.setattr(llm_claude, "write_ir", write_ir)
    monkeypatch.setattr(guides, "load", lambda name: "guide text")
    monkeypatch.setattr(guides, "load_image_pe", lambda name: "pinned %s prompt" % name)
    monkeypatch.setattr(nodes, "_prompt_dir", lambda: str(tmp_path))
    monkeypatch.setattr(nodes, "_PROMPTS", {})
    frame = torch.zeros(1, 64, 64, 3)

    def ref():
        nodes.H3ProContextIR.execute("she turns", 1280, 768, 124, nodes.PROVIDERS[0], "claude-opus-5-5", "medium",
                                     "auto", "", "auto", "auto", "", True, 7, first_frame=frame,
                                     character_refs={"picture_2": frame})

    ref()
    ref()
    assert len(calls) == 1
    monkeypatch.setattr(ref_ir, "RULES", ref_ir.RULES + "\nA new rule.")
    ref()
    assert len(calls) == 2

    def image():
        image_prompt.H3ProImagePrompt.execute("a red door", "1:1", 4.0, 2.0, image_prompt.PROVIDERS[0],
                                              "claude-opus-5-5", "medium", True, 7)

    image()
    image()
    assert len(calls) == 3
    wrap = image_prompt.user_message
    monkeypatch.setattr(image_prompt, "user_message", lambda *a: wrap(*a) + "\nA new wrapper line.")
    image()
    assert len(calls) == 4


def test_remake_prompt_cache_goes_stale_when_the_writer_changes(tmp_path, monkeypatch):
    calls = []
    fields = {"subject_definitions": "<Video 1> is the source clip. <Picture 1> is the new look.",
              "summary": "[video editing + character replacement] The dancer becomes Santa Claus.",
              "retention_analysis": "<Video 1>: the motion.", "detailed_description": "00:00.000 Santa dances.",
              "overall_soundscape": "Music.", "non_diegetic_music": "N/A"}

    def write_ir(system, user, images, model, effort, schema=None):
        calls.append(system)
        return dict(fields), "claude usage"

    monkeypatch.setattr(llm_claude, "write_ir", write_ir)
    monkeypatch.setattr(guides, "load", lambda name: "guide text")
    monkeypatch.setattr(nodes, "_prompt_dir", lambda: str(tmp_path))
    monkeypatch.setattr(nodes, "_PROMPTS", {})
    # the contact sheet needs Pillow, which CI doesn't install; any image made from the frames keys the same way
    monkeypatch.setattr(remake_prompt, "contact_sheet", lambda frames, start=0: frames[:1])
    source, ref = torch.rand(124, 48, 64, 3), torch.rand(1, 48, 64, 3)

    def run():
        remake_prompt.RemakePrompt.execute("the dancer becomes Santa", "swap (people)", source, ref, "72", 124, 39, 17,
                                           nodes.PROVIDERS[0], "claude-opus-5-5", "medium", "", 0)

    run()
    run()
    assert len(calls) == 1
    monkeypatch.setattr(remake_prompt, "RULES", remake_prompt.RULES + "\nA new rule.")
    run()
    assert len(calls) == 2 and calls[-1].count("A new rule.") == 1  # the system prompt it keyed on is the one sent


def test_remake_nodes_stop_on_another_frame_rate(monkeypatch):
    import pytest
    source, ref = torch.zeros(124, 48, 64, 3), torch.zeros(1, 48, 64, 3)
    with pytest.raises(ValueError, match="30.000 fps"):
        remake_prompt.RemakePrompt.execute("snow", "swap (people)", source, ref, "", 124, 39, 17, "claude",
                                           "claude-opus-5-5", "medium", "", 0, fps=30.0)
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_custom_sampler", types.SimpleNamespace(Guider_Basic=None))
    monkeypatch.setitem(sys.modules, "latent_preview", types.ModuleType("latent_preview"))
    with pytest.raises(ValueError, match="25.000 fps"):
        remake.RemakeHoldSampler.execute(None, None, None, None, source, "", ref, "", 480, 124, 39, 17, 0.9, None,
                                         torch.tensor(remake.SCHEDULES["swap"]), 0, 0, 0, fps=25.0)


def test_mask_to_latent_grid_static_and_temporal():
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
    gray = torch.linspace(0.05, 0.95, 64 * 64).reshape(1, 64, 64, 1).expand(1, 64, 64, 3).clone()
    assert refgen._color_score(gray) < refgen.MAX_TONED_SCORE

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


def test_remake_frame_latent_mapping():
    assert remake.frames_to_latents(5) == 2
    assert remake.frames_to_latents(22) == 7
    assert remake.frames_to_latents(124) == 37
    assert [remake.frame_at_latent(k) for k in range(7)] == [0, 1, 5, 9, 13, 17, 18]


def test_remake_plan_windows():
    # Example 07: 294 frames in three 124-frame windows stepping 85 frames, no padding
    assert remake.plan_windows(294, 124, 39, 17) == ([(0, 124), (85, 124), (170, 124)], 294)
    # a last window that would overrun starts as late as the grid allows (overlapping more), padding at most 16 frames
    wins, padded = remake.plan_windows(300, 124, 39, 17)
    assert wins == [(0, 124), (85, 124), (170, 124), (187, 124)] and padded == 311
    assert all(a % 17 == 0 for a, _ in wins) and padded - 300 < 17
    # every window keeps at least the hold inside its overlap with the previous one
    for total in range(125, 700, 7):
        wins, padded = remake.plan_windows(total, 124, 39, 17)
        assert padded >= total and padded - total < 17
        for (a0, n0), (a1, _) in zip(wins, wins[1:]):
            assert a1 % 17 == 0 and (a0 + n0) - a1 >= 22
    # a short shot is one window of at least 90 frames, 17n+5
    assert remake.plan_windows(40, 124, 39, 17) == ([(0, 90)], 90)
    assert remake.plan_windows(100, 124, 39, 17) == ([(0, 107)], 107)
    for bad in [(294, 120, 39, 17), (294, 124, 40, 17), (294, 124, 22, 34), (294, 124, 39, 10)]:
        try:
            remake.plan_windows(*bad)
        except ValueError:
            continue
        raise AssertionError("accepted %r" % (bad,))


def test_remake_checks_fps_and_pin_shape():
    import pytest
    encode.check_fps(None)
    encode.check_fps(24.0)
    encode.check_fps(23.976)
    with pytest.raises(ValueError, match="30.000 fps"):
        encode.check_fps(30.0)
    assert remake.check_fps is encode.check_fps and remake_prompt.remake.check_fps is encode.check_fps

    four_three = torch.zeros(1, 768, 1024, 3)
    cropped = torch.zeros(1, 768, 1024, 3)
    wide = torch.zeros(1, 720, 1280, 3)
    assert remake.pin_aspect_warnings([four_three], [72], 640, 480) == []
    assert remake.pin_aspect_warnings([four_three], [], 1280, 720) == []  # unpinned: a plain reference, any shape
    warn = remake.pin_aspect_warnings([cropped, wide], [72, 200], 1280, 720)
    assert len(warn) == 1 and warn[0].startswith("Picture 1 is 1024x768") and "stretched" in warn[0]
    assert "frame 72" in warn[0]


def test_remake_warns_on_the_other_tasks_schedule():
    swap = torch.tensor(remake.SCHEDULES["swap"])
    edit = torch.tensor(remake.SCHEDULES["edit"])
    swap_prompt = "subject_definitions: ...\nsummary: [video editing + character replacement] The dancer ..."
    edit_prompt = "subject_definitions: ...\nsummary: [video editing] Snow falls ..."
    assert remake.schedule_warnings([swap_prompt], swap) == []
    assert remake.schedule_warnings([edit_prompt, edit_prompt], edit) == []
    assert remake.schedule_warnings(["no tag at all"], edit) == []
    warn = remake.schedule_warnings([edit_prompt], swap)
    assert len(warn) == 1 and "written for edit" in warn[0] and "disconnect sigmas" in warn[0]
    assert "written for swap" in remake.schedule_warnings([swap_prompt], edit)[0]
    mixed = remake.schedule_warnings([swap_prompt, edit_prompt, edit_prompt], swap)  # one window per prompt part
    assert len(mixed) == 1 and mixed[0].startswith("windows 2, 3 are written for edit (their summaries start")
    one = remake.schedule_warnings([swap_prompt, edit_prompt, swap_prompt], swap)
    assert one[0].startswith("window 2 is written for edit (its summary starts")
    repeated = remake.schedule_warnings([edit_prompt] * 3, swap)  # split_prompts repeats one prompt per window
    assert repeated[0].startswith("the prompt is written for edit (its summary starts")
    assert remake_prompt.TASKS["swap (people)"]["tag"] == remake.TASK_TAGS["swap"]
    quoted = edit_prompt + "\ndetailed_description: unlike a [video editing + character replacement] run, nothing ..."
    assert "written for edit" in remake.schedule_warnings([quoted], swap)[0]  # only the summary's own tag counts


def test_remake_prompts_pins_and_padding():
    assert remake.split_prompts("one", 3) == ["one"] * 3
    assert remake.split_prompts("a\n---\nb\n  ---  \nc", 3) == ["a", "b", "c"]
    assert remake.split_prompts("a --- not a separator", 2) == ["a --- not a separator"] * 2
    for bad in [("a\n---\nb", 3), ("  \n---\n", 1)]:
        try:
            remake.split_prompts(*bad)
        except ValueError:
            continue
        raise AssertionError("accepted %r" % (bad,))
    assert remake.parse_pins("72", 1, 294) == [72]
    assert remake.parse_pins("12, 190", 2, 294) == [12, 190]
    assert remake.parse_pins("", 2, 294) == []
    for bad in [("72", 2, 294), ("300", 1, 294)]:
        try:
            remake.parse_pins(*bad)
        except ValueError:
            continue
        raise AssertionError("accepted %r" % (bad,))
    # a pin conditions the window whose redrawn part holds it, relative to the window
    assert remake.window_pins([72, 230], 0, 124, 0) == [(0, 72)]
    assert remake.window_pins([72, 230], 170, 124, 17) == [(1, 60)]
    assert remake.window_pins([90], 85, 124, 17) == []  # inside the hold
    assert remake.bounce_index(4, 9) == [0, 1, 2, 3, 2, 1, 0, 1, 2]
    assert remake.bounce_index(1, 3) == [0, 0, 0]
    assert remake.stamps(124)[:2] == [0.25, 1.25]
    assert remake.canvas(640, 480, 480) == (640, 480)
    assert remake.canvas(1920, 1080, 480) == (864, 480)
    assert remake.canvas(1080, 1920, 736) == (736, 1312)
    # the cache keys frames by content: a fresh copy matches, one changed value doesn't
    a = torch.rand(3, 8, 8, 3)
    assert remake.fingerprint(a) == remake.fingerprint(a.clone())
    b = a.clone()
    b[1, 2, 3, 0] += 0.001
    assert remake.fingerprint(a) != remake.fingerprint(b)
    assert remake.fingerprint(a) != remake.fingerprint(a.reshape(3, 8, 24))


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

    c1 = llm_claude._client()
    c2 = llm_claude._client()
    assert c1 is c2 and c1.api_key is None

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
    monkeypatch.setattr(accelerate, "_dense_int8_attention", lambda device=None: "int8")
    _sparse_module(monkeypatch, Patch)
    assert accelerate.describe_acceleration(model, "auto") == ", fast (INT8 + Sol-Attn)"
    assert accelerate.describe_acceleration(model, "dense int8") == ", fast (INT8)"
    kitchen.available = False  # no compiled kernel for this GPU
    assert accelerate.describe_acceleration(model, "auto") == ", fast (INT8)"
    kitchen.available = True
    _sparse_module(monkeypatch, object)  # a ComfyUI whose patch can't be built
    assert accelerate.describe_acceleration(model, "auto") == ", fast (INT8)"


def test_fast_sampling_on_a_mac_reports_what_runs(monkeypatch):
    attn = accelerate.comfy.ldm.modules.attention
    monkeypatch.setattr(attn, "COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE", True)
    monkeypatch.setattr(attn, "get_attention_function", lambda name, default: "int8", raising=False)

    class Kitchen:  # comfy_kitchen: INT8 attention on CUDA only, no Sol-Attn
        def int8_attention_is_available(self, device=None):
            return device is None or device.type == "cuda"

    monkeypatch.setattr(accelerate, "_kitchen", lambda: Kitchen())
    assert accelerate._dense_int8_attention(torch.device("cuda:0")) == "int8"
    assert accelerate._dense_int8_attention(torch.device("mps")) is None

    class OldKitchen:  # an older comfy_kitchen whose check takes no device
        def int8_attention_is_available(self):
            return True

    monkeypatch.setattr(accelerate, "_kitchen", lambda: OldKitchen())
    assert accelerate._dense_int8_attention(torch.device("cuda:0")) == "int8"
    assert accelerate._dense_int8_attention(torch.device("cpu")) is None
    monkeypatch.setattr(accelerate, "_kitchen", lambda: Kitchen())

    monkeypatch.setattr(accelerate, "_h3_diffusion_model", lambda m: object())
    monkeypatch.setattr(accelerate, "_is_image_model", lambda m: False)
    mac = types.SimpleNamespace(model_options={}, load_device=torch.device("mps"))
    summary = accelerate._node_summary(mac, "auto")
    assert summary.startswith("auto: fast blocks\n- INT8 attention and Sol-Attn need an NVIDIA GPU")
    assert "on mps only the fast blocks run" in summary
    nvidia = types.SimpleNamespace(model_options={}, load_device=torch.device("cuda:0"))
    assert "fast (INT8)" in accelerate._node_summary(nvidia, "dense int8")

    class OldGpuKitchen:  # a CUDA GPU below the RTX 20-series: no INT8, no Sol-Attn
        def int8_attention_is_available(self, device=None):
            return False

    monkeypatch.setattr(accelerate, "_kitchen", lambda: OldGpuKitchen())
    monkeypatch.setattr(torch.version, "cuda", "12.6", raising=False)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (6, 1))
    summary = accelerate._node_summary(nvidia, "dense int8")
    assert summary.startswith("dense int8: fast blocks\n- INT8 attention can't run on this GPU: it needs an NVIDIA "
                              "GTX 16 or RTX 20-series")
    assert accelerate._node_summary(nvidia, "auto").startswith(
        "auto: fast blocks\n- INT8 attention and Sol-Attn can't run on this GPU: they need")
    assert "- INT8 attention needs an NVIDIA GPU" in accelerate._node_summary(mac, "dense int8")


def test_fast_sampling_summary_reports_the_real_reason(monkeypatch):
    attn = accelerate.comfy.ldm.modules.attention
    monkeypatch.setattr(attn, "COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE", True)
    monkeypatch.setattr(attn, "get_attention_function", lambda name, default: "int8", raising=False)
    monkeypatch.setattr(accelerate, "_h3_diffusion_model", lambda m: object())
    monkeypatch.setattr(accelerate, "_is_image_model", lambda m: False)

    cuda_model = types.SimpleNamespace(model_options={}, load_device=torch.device("cuda:0"))
    mps_model = types.SimpleNamespace(model_options={}, load_device=torch.device("mps"))
    cpu_model = types.SimpleNamespace(model_options={}, load_device=torch.device("cpu"))

    def set_env(cuda_ver, hip_ver, cap, cuda_avail=True):
        monkeypatch.setattr(torch.version, "cuda", cuda_ver, raising=False)
        monkeypatch.setattr(torch.version, "hip", hip_ver, raising=False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_avail)
        if callable(cap):
            monkeypatch.setattr(torch.cuda, "get_device_capability", cap)
        else:
            monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cap)

    class _Kitchen:
        def __init__(self, int8=False, sol=False, backends=None, hip_mod=None):
            self._int8 = int8
            self._sol = sol
            self._backends = backends
            if hip_mod is not None:
                self.backends = types.SimpleNamespace(hip=hip_mod)

        def int8_attention_is_available(self, device=None):
            return self._int8

        def sol_attn_chunked(self):
            pass

        def sol_attn_is_available(self, device=None):
            return self._sol

        def list_backends(self):
            if callable(self._backends):
                return self._backends()
            return self._backends if self._backends is not None else {}

    class _PatchWithChunked:
        def __init__(self, tau, topk_ratio, vsa, spark_attn, sigma_start, sigma_end, min_tokens, dense_blocks,
                     sink_conditioning, extra_tokens, verbose):
            pass

        def sol_attn_chunked(self):
            pass

    class _PatchWithoutChunked:  # ComfyUI 0.45-0.46
        def __init__(self, tau, topk_ratio, vsa, sigma_start, sigma_end, min_tokens, dense_blocks,
                     sink_conditioning, extra_tokens, verbose):
            pass

    _sparse_module(monkeypatch, _PatchWithChunked)

    # 1. RTX card on cu128 (both kernels off -> fast blocks): name CUDA 12.8 and suggest cu130, never blame the GPU
    set_env("12.8", None, (8, 9))
    monkeypatch.setattr(accelerate, "_kitchen", lambda: _Kitchen(
        backends={"cuda": {"available": True, "disabled": True, "unavailable_reason": None}}
    ))
    s = accelerate._node_summary(cuda_model, "auto")
    assert s == ("auto: fast blocks\n- INT8 attention and Sol-Attn need CUDA 13 or newer, but PyTorch is built for "
                 "CUDA 12.8; update PyTorch to a cu130 or newer build (only the fast blocks run)")
    assert "can't run on this GPU" not in s
    s_dense = accelerate._node_summary(cuda_model, "dense int8")
    assert s_dense == ("dense int8: fast blocks\n- INT8 attention needs CUDA 13 or newer, but PyTorch is built for "
                       "CUDA 12.8; update PyTorch to a cu130 or newer build (only the fast blocks run)")
    # GTX 16-series (SM 7.5) is the lowest Turing card supported by CUDA 13 and these kernels
    set_env("12.6", None, (7, 5))
    assert "CUDA 12.6" in accelerate._node_summary(cuda_model, "auto")
    assert "cu130" in accelerate._node_summary(cuda_model, "auto")
    # If INT8 loaded on cu128 while quant_ops disabled the cuda registry for Sol-Attn, auto still names cu130
    set_env("12.8", None, (8, 9))
    monkeypatch.setattr(accelerate, "_kitchen", lambda: _Kitchen(
        int8=True, sol=False, backends={"cuda": {"available": True, "disabled": True, "unavailable_reason": None}}
    ))
    s_sol_cu128 = accelerate._node_summary(cuda_model, "auto")
    assert s_sol_cu128 == ("auto: fast (INT8)\n- Sol-Attn needs CUDA 13 or newer, but PyTorch is built for CUDA 12.8; "
                           "update PyTorch to a cu130 or newer build (running dense INT8)")

    # 2. GTX 10-series (Pascal, 6.1) on cu126 and Volta (7.0) on cu128: blame GPU, NEVER suggest cu130
    monkeypatch.setattr(accelerate, "_kitchen", lambda: _Kitchen())
    for cuda_ver, cap in (("12.6", (6, 1)), ("12.8", (7, 0))):
        set_env(cuda_ver, None, cap)
        s_old = accelerate._node_summary(cuda_model, "auto")
        assert s_old == ("auto: fast blocks\n- INT8 attention and Sol-Attn can't run on this GPU: they need an NVIDIA "
                         "GTX 16 or RTX 20-series or newer, or an AMD Radeon RX 7000-series or newer under ROCm; "
                         "only the fast blocks run")
        assert "cu130" not in s_old and "CUDA 13" not in s_old

    # 3. RTX on cu130 with kernels missing for another reason: generic message (+ unavailable_reason), no GPU blame
    set_env("13.0", None, (12, 0))
    monkeypatch.setattr(accelerate, "_kitchen", lambda: _Kitchen(
        backends={"cuda": {"available": False, "disabled": False,
                           "unavailable_reason": "Failed to load extension:\nDLL load failed"}}
    ))
    s_reason = accelerate._node_summary(cuda_model, "auto")
    assert s_reason == ("auto: fast blocks\n- INT8 attention and Sol-Attn are unavailable on this setup "
                        "(Failed to load extension: DLL load failed); only the fast blocks run")
    assert "can't run on this GPU" not in s_reason and "cu130" not in s_reason
    monkeypatch.setattr(accelerate, "_kitchen", lambda: _Kitchen(backends={}))
    s_generic = accelerate._node_summary(cuda_model, "auto")
    assert s_generic == "auto: fast blocks\n- INT8 attention and Sol-Attn are unavailable on this setup; only the fast blocks run"
    assert accelerate._node_summary(cuda_model, "dense int8") == (
        "dense int8: fast blocks\n- INT8 attention is unavailable on this setup; only the fast blocks run"
    )
    # Missing/raising probes fall back cleanly to the generic message
    set_env("13.0", None, lambda device=None: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(accelerate, "_kitchen", lambda: _Kitchen(
        backends=lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    ))
    assert accelerate._node_summary(cuda_model, "auto") == s_generic
    # and never advise an update when the GPU is unknown: it could be one that CUDA 13 dropped
    monkeypatch.setattr(torch.version, "cuda", "12.6", raising=False)
    assert accelerate._node_summary(cuda_model, "auto") == s_generic

    # 4. AMD ROCm (cuda is None, hip is set): never mention CUDA 13; read hip's reason, not cuda's
    set_env(None, "6.2.41133", lambda device=None: (_ for _ in ()).throw(AssertionError("don't read SM cap on ROCm")))
    monkeypatch.setattr(accelerate, "_kitchen", lambda: _Kitchen(backends={
        "cuda": {"available": False, "disabled": False, "unavailable_reason": "PyTorch ROCm/HIP build"},
        "hip": {"available": False, "disabled": False, "unavailable_reason": "HIP extension not built"},
    }))
    s_rocm = accelerate._node_summary(cuda_model, "auto")
    assert s_rocm == ("auto: fast blocks\n- INT8 attention and Sol-Attn are unavailable on this setup "
                      "(HIP extension not built); only the fast blocks run")
    assert "CUDA 13" not in s_rocm and "cu130" not in s_rocm and "ROCm/HIP build" not in s_rocm
    monkeypatch.setattr(accelerate, "_kitchen", lambda: _Kitchen(backends={}))
    s_rocm_plain = accelerate._node_summary(cuda_model, "auto")
    assert s_rocm_plain == s_generic and "CUDA 13" not in s_rocm_plain and "cu130" not in s_rocm_plain
    # RDNA2 under ROCm (hip registered for elementwise ops, has_wmma=False): old GPU message, no CUDA 13
    rdna2_hip = types.SimpleNamespace(is_available=lambda: True, has_wmma=lambda: False)
    monkeypatch.setattr(accelerate, "_kitchen", lambda: _Kitchen(
        backends={"hip": {"available": True, "disabled": False, "unavailable_reason": None}},
        hip_mod=rdna2_hip,
    ))
    s_rdna2 = accelerate._node_summary(cuda_model, "auto")
    assert "can't run on this GPU" in s_rdna2 and "CUDA 13" not in s_rdna2 and "cu130" not in s_rdna2

    # 5. Non-CUDA devices (mps, cpu): never mention CUDA 13, even if torch.version.cuda is set
    set_env("12.8", None, (8, 9))
    monkeypatch.setattr(accelerate, "_kitchen", lambda: None)
    for dev_model, dev_name in ((mps_model, "mps"), (cpu_model, "cpu")):
        s_dev = accelerate._node_summary(dev_model, "auto")
        assert s_dev == (
            "auto: fast blocks\n- INT8 attention and Sol-Attn need an NVIDIA GPU (CUDA) or an AMD GPU with ROCm; "
            "on %s only the fast blocks run, a smaller speedup that hasn't been measured there" % dev_name
        )
        assert "CUDA 13" not in s_dev and "cu130" not in s_dev

    # 6. comfy_kitchen missing or failed to import on CUDA/ROCm
    set_env("12.8", None, (8, 9))
    monkeypatch.setattr(attn, "COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE", False)
    monkeypatch.setattr(accelerate, "_kitchen", lambda: None)
    s_nock = accelerate._node_summary(cuda_model, "auto")
    assert s_nock == ("auto: fast blocks\n- INT8 attention and Sol-Attn need ComfyUI's comfy_kitchen package, "
                      "which isn't installed or failed to import; only the fast blocks run")
    assert "cu130" not in s_nock and "can't run on this GPU" not in s_nock
    assert accelerate._node_summary(cuda_model, "dense int8") == (
        "dense int8: fast blocks\n- INT8 attention needs ComfyUI's comfy_kitchen package, which isn't installed or "
        "failed to import; only the fast blocks run"
    )

    # 7. ComfyUI 0.45-0.46 without SparseAttnPatch.sol_attn_chunked (RTX on cu130, INT8 works)
    set_env("13.0", None, (12, 0))
    monkeypatch.setattr(attn, "COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE", True)
    monkeypatch.setattr(accelerate, "_kitchen", lambda: _Kitchen(int8=True, sol=True))
    _sparse_module(monkeypatch, _PatchWithoutChunked)
    s_old_comfy = accelerate._node_summary(cuda_model, "auto")
    assert s_old_comfy == "auto: fast (INT8)\n- Sol-Attn needs ComfyUI 0.47 or newer; running dense INT8"
    # If SparseAttnPatch HAS sol_attn_chunked but fails to instantiate for another reason, don't blame ComfyUI 0.47
    class _PatchChangedInit:
        def __init__(self, required_later):
            pass

        def sol_attn_chunked(self):
            pass

    _sparse_module(monkeypatch, _PatchChangedInit)
    assert accelerate._node_summary(cuda_model, "auto") == (
        "auto: fast (INT8)\n- Sol-Attn is unavailable on this setup; running dense INT8"
    )

    # 8. Everything working: no warning lines
    _sparse_module(monkeypatch, _PatchWithChunked)
    assert accelerate._node_summary(cuda_model, "auto") == "auto: fast (INT8 + Sol-Attn)"
    assert accelerate._node_summary(cuda_model, "dense int8") == "dense int8: fast (INT8)"
    monkeypatch.setattr(accelerate, "_is_image_model", lambda m: True)
    assert accelerate._node_summary(cuda_model, "auto") == "auto (H3-Image): fast (INT8)"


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


class _FakeModelSampling:
    def percent_to_sigma(self, percent):
        return 1.0 - float(percent)


class _FakeModelPatcher:
    """Minimal ModelPatcher stand-in exercising clone, patches_replace, attention override, callbacks, and wrappers."""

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
        import copy as _copy
        m = _FakeModelPatcher(self._dm)
        m.load_device = self.load_device
        m.model_options = _copy.deepcopy(self.model_options)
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

    def add_wrapper_with_key(self, wrapper_type, key, wrapper):
        self.wrappers.setdefault(wrapper_type, {}).setdefault(key, []).append(wrapper)

    def remove_wrappers_with_key(self, wrapper_type, key):
        self.wrappers.get(wrapper_type, {}).pop(key, None)


def _install_fake_minimax_models(monkeypatch):
    class FakeH3Video:
        audio_latents_dim = 32

        def __init__(self):
            self.blocks = [object(), object()]

    class FakeH3Image(FakeH3Video):
        audio_latents_dim = None

    mod = types.ModuleType("comfy.ldm.minimax.model")
    mod.MiniMaxH3Model = FakeH3Video
    mod.MiniMaxH3ImageModel = FakeH3Image
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax", types.ModuleType("comfy.ldm.minimax"))
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax.model", mod)
    return FakeH3Video, FakeH3Image


def test_apply_on_a_mac_sets_no_int8_or_sparse_attention(monkeypatch):
    FakeH3Video, _ = _install_fake_minimax_models(monkeypatch)
    monkeypatch.setattr(accelerate.comfy.patcher_extension, "CallbacksMP",
                        types.SimpleNamespace(ON_CLEANUP="on_cleanup"))
    monkeypatch.setattr(accelerate.comfy.patcher_extension, "WrappersMP",
                        types.SimpleNamespace(SAMPLER_SAMPLE="sampler_sample"))
    attn = accelerate.comfy.ldm.modules.attention
    monkeypatch.setattr(attn, "COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE", True)
    monkeypatch.setattr(attn, "get_attention_function", lambda name, default: (lambda *a, **k: None), raising=False)

    class Kitchen:  # comfy_kitchen on a machine whose kernels are CUDA only
        def sol_attn_chunked(self):
            pass

        def sol_attn_is_available(self, device=None):
            return device is None or device.type == "cuda"

        def int8_attention_is_available(self, device=None):
            return device is None or device.type == "cuda"

    class Patch:  # a patch this ComfyUI could build, so only the device check keeps it off
        def __init__(self, tau, topk_ratio, vsa, spark_attn, sigma_start, sigma_end, min_tokens, dense_blocks,
                     sink_conditioning, extra_tokens, verbose):
            pass

        def sol_attn_chunked(self):
            pass

    monkeypatch.setattr(accelerate, "_kitchen", lambda: Kitchen())
    _sparse_module(monkeypatch, Patch)
    nvidia = accelerate.apply_h3_acceleration(_FakeModelPatcher(FakeH3Video()), mode="auto")
    assert "h3pro_accel" in nvidia.wrappers["sampler_sample"]  # the same setup on CUDA does get Sol-Attn
    mac = _FakeModelPatcher(FakeH3Video())
    mac.load_device = torch.device("mps")
    fast = accelerate.apply_h3_acceleration(mac, mode="auto")
    assert "optimized_attention_override" not in fast.model_options["transformer_options"]
    assert "h3pro_accel" not in fast.wrappers.get("sampler_sample", {})
    assert fast.model_options["transformer_options"]["patches_replace"]["dit"]  # the fast blocks still apply


def test_apply_strip_and_chaining_h3_acceleration(monkeypatch):
    FakeH3Video, _ = _install_fake_minimax_models(monkeypatch)
    monkeypatch.setattr(accelerate.comfy.patcher_extension, "CallbacksMP",
                        types.SimpleNamespace(ON_CLEANUP="on_cleanup"))
    monkeypatch.setattr(accelerate.comfy.patcher_extension, "WrappersMP",
                        types.SimpleNamespace(SAMPLER_SAMPLE="sampler_sample"))

    created_patches = []

    class FakeSparsePatch:
        def __init__(self, tau, topk_ratio, vsa, spark_attn, sigma_start, sigma_end, min_tokens, dense_blocks,
                     sink_conditioning, extra_tokens, verbose):
            self.sigma_start = sigma_start
            self.resets = 0
            created_patches.append(self)

        def reset(self):
            self.resets += 1

        def sol_attn_chunked(self):
            pass

    class FakeKitchen:
        def sol_attn_chunked(self):
            pass

        def sol_attn_is_available(self, device=None):
            return True

    _sparse_module(monkeypatch, FakeSparsePatch)
    monkeypatch.setattr(accelerate, "_kitchen", lambda: FakeKitchen())
    monkeypatch.setattr(accelerate, "_dense_int8_attention", lambda device=None: (lambda *a, **k: None))

    upstream_patch = lambda args, extra: extra["original_block"](args)
    base = _FakeModelPatcher(FakeH3Video())
    base.set_model_patch_replace(upstream_patch, "dit", "double_block", 0)

    fast = accelerate.apply_h3_acceleration(base, mode="auto")
    assert accelerate.get_acceleration_info(fast)["mode"] == "auto"
    assert accelerate.get_acceleration_info(fast)["enable_sparse"] is True
    assert not accelerate._has_external_attn_override(fast.model_options["transformer_options"])
    assert "h3pro_accel" in fast.callbacks["on_cleanup"]
    assert "h3pro_accel" in fast.wrappers["sampler_sample"]
    assert fast.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 0)]._h3pro_accel_prev is upstream_patch

    prep = fast.wrappers["sampler_sample"]["h3pro_accel"][0]
    sp = created_patches[-1]
    guider = types.SimpleNamespace(model_patcher=fast)
    full_sigmas = torch.linspace(1.0, 0.0, 11)
    assert prep(lambda *a, **k: "pass1", guider, full_sigmas, {}) == "pass1"
    assert abs(sp.sigma_start - (float(full_sigmas[2]) + 1e-4)) < 1e-6
    hires_sigmas = torch.tensor([0.84, 0.60, 0.30, 0.0])
    assert prep(lambda *a, **k: "pass2", guider, hires_sigmas, {}) == "pass2"
    assert sp.sigma_start == 1.0
    assert sp.resets == 2
    fast.callbacks["on_cleanup"]["h3pro_accel"][0](fast)
    assert abs(sp.sigma_start - 0.8) < 1e-6

    dense = accelerate.apply_h3_acceleration(fast, mode="dense int8")
    assert accelerate.get_acceleration_info(dense)["mode"] == "dense int8"
    assert "sampler_sample" not in dense.wrappers
    assert dense.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 0)]._h3pro_accel_prev is upstream_patch

    off = accelerate.apply_h3_acceleration(dense, mode="off (stock)")
    assert accelerate.get_acceleration_info(off) is None
    assert off.callbacks == {}
    assert off.wrappers == {}
    assert "optimized_attention_override" not in off.model_options["transformer_options"]
    assert off.model_options["transformer_options"]["patches_replace"]["dit"] == {("double_block", 0): upstream_patch}

    clean_base = _FakeModelPatcher(FakeH3Video())
    fast2 = accelerate.apply_h3_acceleration(clean_base, mode="auto")
    stripped, info = accelerate.strip_h3_acceleration(fast2)
    assert info["mode"] == "auto"
    assert stripped.model_options == {"transformer_options": {}}
    assert stripped.callbacks == {}
    assert stripped.wrappers == {}


def test_h3_image_disables_sparse_and_fast_sampling_node_readouts(monkeypatch):
    FakeH3Video, FakeH3Image = _install_fake_minimax_models(monkeypatch)
    monkeypatch.setattr(accelerate.comfy.patcher_extension, "CallbacksMP",
                        types.SimpleNamespace(ON_CLEANUP="on_cleanup"))
    monkeypatch.setattr(accelerate.comfy.patcher_extension, "WrappersMP",
                        types.SimpleNamespace(SAMPLER_SAMPLE="sampler_sample"))
    monkeypatch.setattr(accelerate.io, "NodeOutput", lambda *args, **kw: (args, kw))
    monkeypatch.setattr(accelerate.ui, "PreviewText", lambda txt: ("preview", txt))

    class FakeKitchen:
        def sol_attn_chunked(self):
            pass

        def sol_attn_is_available(self, device=None):
            return True

    class FakeSparsePatch:
        def __init__(self, tau, topk_ratio, vsa, spark_attn, sigma_start, sigma_end, min_tokens, dense_blocks,
                     sink_conditioning, extra_tokens, verbose):
            self.sigma_start = sigma_start

        def reset(self):
            pass

        def sol_attn_chunked(self):
            pass

    _sparse_module(monkeypatch, FakeSparsePatch)
    monkeypatch.setattr(accelerate, "_kitchen", lambda: FakeKitchen())
    monkeypatch.setattr(accelerate, "_dense_int8_attention", lambda device=None: (lambda *a, **k: None))

    img_model = _FakeModelPatcher(FakeH3Image())
    (out_img,), kw_img = accelerate.H3ProFastSampling.execute(img_model, speed="auto")
    assert accelerate.get_acceleration_info(out_img)["enable_sparse"] is False
    assert "sampler_sample" not in out_img.wrappers
    assert kw_img["ui"] == ("preview", "auto (H3-Image): fast (INT8)")

    vid_model = _FakeModelPatcher(FakeH3Video())
    (out_vid,), kw_vid = accelerate.H3ProFastSampling.execute(vid_model, speed="auto")
    assert kw_vid["ui"] == ("preview", "auto: fast (INT8 + Sol-Attn)")

    (out_off,), kw_off = accelerate.H3ProFastSampling.execute(out_vid, speed="off (stock)")
    assert accelerate.get_acceleration_info(out_off) is None
    assert kw_off["ui"] == ("preview", "off (stock): removed upstream Fast Sampling")

    other_model = _FakeModelPatcher(object())
    (out_other,), kw_other = accelerate.H3ProFastSampling.execute(other_model, speed="auto")
    assert out_other is other_model
    assert kw_other["ui"] == ("preview", "not a MiniMax H3 model; left untouched")


def test_external_attention_override_distinguished_from_our_int8(monkeypatch):
    FakeH3Video, _ = _install_fake_minimax_models(monkeypatch)
    monkeypatch.setattr(accelerate.comfy.patcher_extension, "CallbacksMP",
                        types.SimpleNamespace(ON_CLEANUP="on_cleanup"))
    monkeypatch.setattr(accelerate.comfy.patcher_extension, "WrappersMP",
                        types.SimpleNamespace(SAMPLER_SAMPLE="sampler_sample"))
    monkeypatch.setattr(accelerate, "_kitchen", lambda: None)
    monkeypatch.setattr(accelerate, "_dense_int8_attention", lambda device=None: (lambda *a, **k: None))

    base = _FakeModelPatcher(FakeH3Video())
    fast = accelerate.apply_h3_acceleration(base, mode="dense int8")
    t_opts = fast.model_options["transformer_options"]
    assert "optimized_attention_override" in t_opts
    assert not accelerate._has_external_attn_override(t_opts)
    assert accelerate.describe_acceleration(fast, "dense int8") == ", fast (INT8)"

    downstream = fast.clone()
    downstream.model_options["transformer_options"]["optimized_attention_override"] = lambda *a, **k: None
    assert accelerate._has_external_attn_override(downstream.model_options["transformer_options"])
    assert accelerate.describe_acceleration(downstream, "auto") == ", fast blocks (upstream attention kept)"


def test_refgen_batched_strips_upstream_fast_sampling(monkeypatch):
    _, FakeH3Image = _install_fake_minimax_models(monkeypatch)
    monkeypatch.setattr(accelerate.comfy.patcher_extension, "CallbacksMP",
                        types.SimpleNamespace(ON_CLEANUP="on_cleanup"))
    monkeypatch.setattr(accelerate.comfy.patcher_extension, "WrappersMP",
                        types.SimpleNamespace(SAMPLER_SAMPLE="sampler_sample",
                                              DIFFUSION_MODEL="diffusion_model",
                                              APPLY_MODEL="apply_model"))
    monkeypatch.setattr(accelerate, "_kitchen", lambda: None)
    monkeypatch.setattr(accelerate, "_dense_int8_attention", lambda device=None: (lambda *a, **k: None))

    # Give FakeModelPatcher the attributes _sample_views_batched checks right after stripping
    model = accelerate.apply_h3_acceleration(_FakeModelPatcher(FakeH3Image()), mode="dense int8")
    assert accelerate.get_acceleration_info(model) is not None

    class FakeH3ImageBase:
        def get_dtype_inference(self):
            return torch.bfloat16

    model.model = FakeH3ImageBase()
    # Stub comfy.model_base + comfy.ldm.minimax.model symbols required by _sample_views_batched
    mm_mod = sys.modules["comfy.ldm.minimax.model"]
    for attr in ("PackedLayout", "SEG_TAG", "VISUAL_COND_TIMESTEP", "_tag_runs",
                 "patchify_video", "rope_rotation_table", "unpatchify_video"):
        setattr(mm_mod, attr, object())
    mb_mod = types.ModuleType("comfy.model_base")
    mb_mod.MiniMaxH3Image = FakeH3ImageBase
    monkeypatch.setitem(sys.modules, "comfy.model_base", mb_mod)

    # Stop right after the eligibility checks (inside memory_required) to confirm it did NOT bail on dit patches
    reached_memory = []

    def stop_at_memory(_shape):
        reached_memory.append(True)
        raise RuntimeError("reached_batched_path")

    model.memory_required = stop_at_memory
    orig_clone = model.clone

    def clone_with_attrs():
        c = orig_clone()
        c.model = model.model
        c.memory_required = stop_at_memory
        return c

    model.clone = clone_with_attrs
    try:
        refgen._sample_views_batched(model, [(0, "a"), (1, "b")], [(64, 64), (64, 64)], [None, None], None, None, 0, 6, None)
    except RuntimeError as e:
        assert str(e) == "reached_batched_path"
    assert reached_memory == [True]


def test_sol_sinks_narrows_remake_prefix_to_trailing_pictures_and_audio():
    class FakeSparse:
        def sinks(self, opts, n_tokens):
            layout = opts["minimax_h3_layout"]
            video_start = next(a for a, _b, k in layout.segments if k == "video")
            audio_start = next((a for a, _b, k in layout.segments if k == "audio"), None)
            blocks = (0, (video_start + 63) // 64)
            sq = (audio_start // 64, blocks[1]) if audio_start is not None else blocks
            return blocks, sq

    sp = FakeSparse()

    # T2V / still-ref (prefix <= 30%): keeps the full [0, video[0]) prefix exact (text + picture + audio)
    still_segs = [(0, 1024, "text"), (1024, 1324, "ref_img"), (1324, 1738, "audio"), (1738, 16000, "video")]
    still_opts = {"minimax_h3_layout": types.SimpleNamespace(seq_len=16000, segments=still_segs)}
    assert accelerate._sol_sinks(sp, still_opts, 16000) == ((0, 28), (20, 28))

    # Viggle Remake (prefix > 30% because <Video 1> sits before video): keeps only trailing picture + audio exact
    remake_segs = [
        (0, 1301, "text"), (1301, 1601, "cond"), (1601, 12701, "ref_img"),
        (12701, 13001, "ref_img"), (13001, 13415, "audio"), (13415, 24515, "video"),
    ]
    remake_opts = {"minimax_h3_layout": types.SimpleNamespace(seq_len=24515, segments=remake_segs)}
    assert accelerate._sol_sinks(sp, remake_opts, 24515) == ((198, 210), (203, 210))

    # Reference video directly before target video (no trailing picture or audio): falls back to text
    vid_only_segs = [(0, 640, "text"), (640, 11740, "ref_img"), (11740, 22840, "video")]
    vid_only_opts = {"minimax_h3_layout": types.SimpleNamespace(seq_len=22840, segments=vid_only_segs)}
    assert accelerate._sol_sinks(sp, vid_only_opts, 22840) == ((0, 10), (0, 10))


def test_sampling_preset_and_remake_take_no_speed():
    import inspect
    assert "speed" not in inspect.signature(nodes.H3ProSamplingPreset.execute).parameters
    assert "speed" not in inspect.signature(remake.RemakeHoldSampler.execute).parameters


def test_remake_prompt_cuts_sheet_and_pictures():
    # a steady shot with one hard cut at frame 30
    frames = torch.full((60, 36, 64, 3), 0.2)
    frames[:, :, :32] += torch.linspace(0, 0.05, 60)[:, None, None, None]  # slow motion, never a cut
    frames[30:] = 0.8
    assert remake_prompt.detect_cuts(frames) == [30]
    assert remake_prompt.detect_cuts(frames[:30]) == []
    assert remake_prompt.sheet_layout(124) == (list(range(0, 124, 12)), 4)
    assert remake_prompt.sheet_layout(345)[1] == 6
    assert remake_prompt.mmss(0) == "00:00.000" and remake_prompt.mmss(123) == "00:05.125"
    # Example 07: the picture pinned at 72 is a keyframe in window 1 and a look reference in windows 2 and 3
    w1 = remake_prompt.picture_lines([72], 1, 0, 124, 0)
    w2 = remake_prompt.picture_lines([72], 1, 85, 124, 17)
    assert "pinned at window frame 72 (00:03.000)" in w1[0]
    assert "outside this window" in w2[0] and "look only" in w2[0]
    assert "previous one" in remake_prompt.picture_lines([90], 1, 85, 124, 17)[0]
    assert "no frame is pinned" in remake_prompt.picture_lines([], 2, 0, 124, 0)[1]


def test_remake_prompt_lint_and_ascii():
    good = remake_prompt.ref_ir.assemble({
        "subject_definitions": "<Video 1> is the source video. <Picture 1> is a frame of the target video.",
        "summary": "[video editing + character replacement] The target video ...",
        "retention_analysis": "<Video 1> (source video editing): fully_preserved - all of it.",
        "detailed_description": "[Shot 1] At 00:03.000 she stands, matching <Picture 1>.",
        "overall_soundscape": "The source soundtrack continues.", "non_diegetic_music": "N/A"})
    assert remake_prompt.lint(good, 124, 1, "swap (people)") == []
    edit = remake_prompt.lint(good, 124, 1, "edit (objects, setting, weather, light)")
    assert edit == ["summary should start with [video editing]"]
    bad = good.replace("00:03.000", "00:07.250").replace("<Picture 1>", "the frame") + " A dim room."
    warnings = remake_prompt.lint(bad, 124, 1, "swap (people)")
    assert any("past the window" in w for w in warnings)
    assert any("never names <Picture 1>" in w for w in warnings)
    assert any("dim" in w for w in warnings)
    assert remake_prompt.fold_ascii("a \u2014 b \u201cc\u201d <d>[French] \u00ab\u2014\u00bb</d>") == \
        'a - b "c" <d>[French] \u00ab\u2014\u00bb</d>'
    # both formats the writer is given name every section it must fill
    for task in remake_prompt.TASKS:
        text = remake_prompt.system_prompt(task, False)
        assert all(f in text for f in remake_prompt.ref_ir.FIELDS) and remake_prompt.TASKS[task]["tag"] in (
            text + remake_prompt.EXAMPLE_SWAP)


def test_plan_chunks_coalesces_small_segments_and_preserves_large_scalars():
    segs = [
        (0, 5, 1),
        (5, 105, 0),
        (105, 256, 1),
        (256, 1264, 0),
        (1264, 1522, 2),
        (1522, 2530, 3),
        (2530, 20000, 0),
    ]
    plan = accelerate._plan_chunks(segs, chunk_size=8192, min_scalar_chunk=2048)
    assert plan[0] == ("mixed", 0, 2530, ((0, 5, 1), (5, 105, 0), (105, 256, 1), (256, 1264, 0), (1264, 1522, 2), (1522, 2530, 3)))
    assert plan[1:] == [
        ("scalar", 2530, 10722, 0),
        ("scalar", 10722, 18914, 0),
        ("scalar", 18914, 20000, 0),
    ]

    assert accelerate._plan_chunks([(0, 100, 2), (100, 300, 2)], chunk_size=8192) == [("scalar", 0, 300, 2)]

    rows = torch.tensor([0, 1, 0, 1, 2, 2], dtype=torch.long)
    t_plan = accelerate._plan_chunks([(0, 4, 1), (4, 10, rows)], chunk_size=8)
    assert len(t_plan) == 2
    assert t_plan[0][0] == "scalar" and t_plan[0][1:4] == (0, 4, 1)
    assert t_plan[1][0] == "mixed" and t_plan[1][1:3] == (4, 10)
    assert torch.equal(t_plan[1][3][0][2], rows)


def test_cast_linear_once_hoists_cast_and_respects_fallbacks(monkeypatch):
    class FakeCastOp:
        comfy_cast_weights = True
        comfy_force_forward = False
        weight_function = []
        bias_function = []

    class FakePlainLinear(torch.nn.Linear, FakeCastOp):
        pass

    class FakeMixedOp(FakeCastOp):
        pass

    class FakeMixedLinear(torch.nn.Module, FakeMixedOp):
        def __init__(self, weight, bias=None, quant_format=None, layout_type="Int8Layout"):
            super().__init__()
            self.weight = weight
            self.bias = bias
            self.quant_format = quant_format
            self.layout_type = layout_type
            self._full_precision_mm = False

        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight, self.bias)

    class FakeQuantTensor:
        def __init__(self, raw):
            self.raw = raw
            self.dtype = raw.dtype

        def to(self, dtype=None):
            return self.raw.to(dtype=dtype)

    cast_calls = []

    class FakeCastCtx:
        def __init__(self, module, *args, **kwargs):
            cast_calls.append((module, kwargs))
            self.module = module

        def __enter__(self):
            return self.module.weight, self.module.bias

        def __exit__(self, *_a):
            return None

    monkeypatch.setattr(accelerate.mm, "in_training", False, raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "CastWeightBiasOp", FakeCastOp, raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "MixedPrecisionOp", FakeMixedOp, raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "QuantizedTensor", FakeQuantTensor, raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "QUANT_ALGOS", {
        "int8_tensorwise": {"quantize_input": False},
        "float8_e4m3fn": {"quantize_input": True},
    }, raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "CastBiasWeightContext", FakeCastCtx, raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "disable_weight_init", types.SimpleNamespace(Linear=FakePlainLinear), raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "manual_cast", types.SimpleNamespace(Linear=FakePlainLinear), raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "run_every_op", lambda: None, raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "_fp16_linear_wanted", lambda _x: False, raising=False)
    monkeypatch.setattr(
        accelerate.comfy.ops,
        "linear_input_act_",
        lambda inp, w, b, act=None, residual=None, residual_scale=None: torch.nn.functional.linear(inp, w, b),
        raising=False,
    )

    x = torch.randn(6, 4)

    lin = FakePlainLinear(4, 3)
    with accelerate._cast_linear_once(lin, x) as prep:
        assert prep is not None
        y0 = accelerate._linear_call(lin, prep, x[:3])
        y1 = accelerate._linear_call(lin, prep, x[3:])
    assert len(cast_calls) == 1
    assert torch.equal(torch.cat([y0, y1], dim=0), torch.nn.functional.linear(x, lin.weight, lin.bias))

    q_int8 = FakeMixedLinear(FakeQuantTensor(lin.weight.detach().clone()), lin.bias.detach().clone(), quant_format="int8_tensorwise")
    with accelerate._cast_linear_once(q_int8, x) as prep:
        assert prep is not None
        assert cast_calls[-1][1]["want_requant"] is True
        out = accelerate._linear_call(q_int8, prep, x)
    assert torch.equal(out, torch.nn.functional.linear(x, lin.weight, lin.bias))

    q_fp8 = FakeMixedLinear(FakeQuantTensor(lin.weight.detach().clone()), quant_format="float8_e4m3fn")
    with accelerate._cast_linear_once(q_fp8, x) as prep:
        assert prep is None

    q_nolayout = FakeMixedLinear(FakeQuantTensor(lin.weight.detach().clone()), quant_format="int8_tensorwise", layout_type=None)
    with accelerate._cast_linear_once(q_nolayout, x) as prep:
        assert prep is not None
        assert cast_calls[-1][1]["want_requant"] is False

    with accelerate._cast_linear_once(torch.nn.Linear(4, 3), x) as prep:
        assert prep is None
    with accelerate._cast_linear_once(lin, x.clone().requires_grad_(True)) as prep:
        assert prep is None
    lin.comfy_force_forward = True
    with accelerate._cast_linear_once(lin, x) as prep:
        assert prep is None
    lin.comfy_force_forward = False
    monkeypatch.setattr(accelerate.mm, "in_training", True, raising=False)
    with accelerate._cast_linear_once(lin, x) as prep:
        assert prep is None


def test_cast_linear_once_unwraps_bypass_lora_and_matches_forward(monkeypatch):
    class FakeWeightAdapterBase:
        def bypass_forward(self, *a, **k):
            pass

        def g(self, y):
            return y

    class FakeLoRAAdapter(FakeWeightAdapterBase):
        def __init__(self, up, down, alpha, multiplier=1.0):
            self.weights = (up, down, alpha, None, None, None)
            self.multiplier = multiplier
            self.is_conv = False

    class FakeBypassHook:
        def __init__(self, module, adapter):
            self.module = module
            self.adapter = adapter
            self.original_forward = module.forward
            self.original_force_forward = False
            module.comfy_force_forward = True
            module.forward = self._bypass_forward

        def _bypass_forward(self, x):
            up, down, alpha = self.adapter.weights[:3]
            scale = (alpha / down.shape[0]) * self.adapter.multiplier
            base = self.original_forward(x)
            return base + torch.nn.functional.linear(torch.nn.functional.linear(x, down), up) * scale

    wa_base = types.ModuleType("comfy.weight_adapter.base")
    wa_base.WeightAdapterBase = FakeWeightAdapterBase
    wa_base.WeightAdapterTrainBase = FakeWeightAdapterBase
    wa_bypass = types.ModuleType("comfy.weight_adapter.bypass")
    wa_bypass.BypassForwardHook = FakeBypassHook
    wa_lora = types.ModuleType("comfy.weight_adapter.lora")
    wa_lora.LoRAAdapter = FakeLoRAAdapter
    monkeypatch.setitem(sys.modules, "comfy.weight_adapter", types.ModuleType("comfy.weight_adapter"))
    monkeypatch.setitem(sys.modules, "comfy.weight_adapter.base", wa_base)
    monkeypatch.setitem(sys.modules, "comfy.weight_adapter.bypass", wa_bypass)
    monkeypatch.setitem(sys.modules, "comfy.weight_adapter.lora", wa_lora)

    class FakeCastOp:
        comfy_cast_weights = False
        comfy_force_forward = False
        weight_function = []
        bias_function = []

    class FakePlainLinear(torch.nn.Linear, FakeCastOp):
        pass

    monkeypatch.setattr(accelerate.mm, "in_training", False, raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "CastWeightBiasOp", FakeCastOp, raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "MixedPrecisionOp", type("_M", (), {}), raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "QuantizedTensor", type("_Q", (), {}), raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "CastBiasWeightContext", object, raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "disable_weight_init", types.SimpleNamespace(Linear=FakePlainLinear), raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "manual_cast", types.SimpleNamespace(Linear=FakePlainLinear), raising=False)
    monkeypatch.setattr(accelerate.comfy.ops, "run_every_op", lambda: None, raising=False)
    monkeypatch.setattr(
        accelerate.comfy.ops,
        "linear_input_act_",
        lambda inp, w, b, act=None, residual=None, residual_scale=None: torch.nn.functional.linear(inp, w, b),
        raising=False,
    )

    torch.manual_seed(0)
    lin = FakePlainLinear(8, 6, bias=False)
    up = torch.randn(6, 4) * 0.2
    down = torch.randn(4, 8) * 0.2
    FakeBypassHook(lin, FakeLoRAAdapter(up, down, alpha=8.0, multiplier=0.75))

    x = torch.randn(5, 8)
    expected = lin(x)
    resid_expected = torch.randn(5, 6)
    gate = torch.randn(6)
    resid_actual = resid_expected.clone()
    resid_expected.addcmul_(expected, gate)

    with accelerate._cast_linear_once(lin, x) as prep:
        assert prep is not None and len(prep[2]) == 1
        actual = accelerate._linear_call(lin, prep, x)
        out_res = accelerate._linear_call(lin, prep, x, residual=resid_actual, residual_scale=gate)
    assert torch.allclose(actual, expected, atol=1e-5)
    assert out_res.data_ptr() == resid_actual.data_ptr()
    assert torch.allclose(resid_actual, resid_expected, atol=1e-5)


def test_seed_and_carry_sparse_pooled_statistics():
    patch = types.SimpleNamespace(pooled={}, min_tokens=16, dense_blocks={1}, sigma_start=0.8)
    torch.manual_seed(3)
    k = torch.randn(32, 4, 128)
    v = torch.randn(32, 4, 128) * 2.0
    opts = {"sigmas": torch.tensor([0.95]), "uuids": ("a",)}

    accelerate._seed_sparse_pooled(patch, 1, 32, opts, k, v)
    accelerate._seed_sparse_pooled(patch, 0, 32, {"sigmas": torch.tensor([0.7]), "uuids": ("a",)}, k, v)
    assert patch.pooled == {}

    accelerate._seed_sparse_pooled(patch, 0, 32, opts, k, v)
    skey = (0, 32, ("a",))
    assert skey in patch.pooled
    km, vs = patch.pooled[skey]
    assert torch.allclose(km, k.mean(dim=0, dtype=torch.float32))
    assert torch.allclose(vs, (v.abs().amax(dim=0).float() * (accelerate.SOL_VSCALE_MARGIN / 127.0)).clamp_min(1e-8))

    # Carries statistics across sequence-length changes (e.g. keyframe release) within the same run
    fkey = accelerate._carry_sparse_pooled(patch, 0, 28, 4, 128, k.device, opts)
    assert fkey == (0, None, ("a",))
    assert (0, 28, ("a",)) in patch.pooled
    assert patch.pooled[(0, 28, ("a",))] is patch.pooled[skey]


def test_remake_dedup_source_vae_encode_is_bit_exact():
    class FakeH3VideoVAE:
        def __init__(self):
            self.not_video = False
            self.seamless_tiling = (False, False)
            self.calls = []
            self.first_stage_model = types.SimpleNamespace(
                clip_length=17,
                token_drop=3,
                encode_temporal=lambda x, dev: None,
            )

        def encode(self, frames):
            # Mimics MiniMaxH3VideoVAE.encode_temporal: independent 17-frame blocks, tail padded with last frame, drop 3
            self.calls.append(int(frames.shape[0]))
            n = int(frames.shape[0])
            parts = []
            for i in range(0, n, 17):
                blk = frames[i:i + 17]
                if blk.shape[0] < 17:
                    blk = torch.cat([blk, blk[-1:].expand(17 - blk.shape[0], -1, -1, -1)], dim=0)
                z_blk = torch.stack([
                    blk[0:1].mean() + torch.zeros(24, 2, 2),
                    blk[1:5].mean() + torch.zeros(24, 2, 2),
                    blk[5:9].mean() + torch.zeros(24, 2, 2),
                    blk[9:13].mean() + torch.zeros(24, 2, 2),
                    blk[13:17].mean() + torch.zeros(24, 2, 2),
                ], dim=1).unsqueeze(0)
                parts.append(z_blk)
            return torch.cat(parts, dim=2)[:, :, :-3]

    torch.manual_seed(5)
    src = torch.rand(294, 4, 4, 3)  # 3 overlapping 124-frame windows: (0,124), (85,124), (170,124)
    uncached = [{"i": 0, "a": 0, "nf": 124}, {"i": 1, "a": 85, "nf": 124}, {"i": 2, "a": 170, "nf": 124}]

    vae_ref = FakeH3VideoVAE()
    expected = {u["i"]: vae_ref.encode(src[u["a"]:u["a"] + u["nf"]]) for u in uncached}

    vae_dedup = FakeH3VideoVAE()
    actual = remake._encode_source_windows(vae_dedup, src, uncached)

    # One full 294-frame run + two 5-frame non-final tails (19 chunks instead of 24!)
    assert vae_dedup.calls == [294, 5, 5]
    for i in range(3):
        assert torch.equal(actual[i], expected[i])

    vae_dedup.seamless_tiling = (True, False)
    assert not remake._supports_dedup_h3_video_encode(vae_dedup)
    vae_dedup.seamless_tiling = (False, False)
    vae_dedup.not_video = True
    assert not remake._supports_dedup_h3_video_encode(vae_dedup)


def test_remake_execute_stages_by_model_and_shortcuts_full_cache(monkeypatch):
    events = []

    class FakeModel:
        def clone(self):
            return self

        def add_wrapper_with_key(self, *a, **k):
            pass

    class FakeClip:
        def tokenize(self, s):
            return {"qwen3vl_32b": [[(len(s), 1.0)]]}

        def encode_from_tokens_scheduled(self, toks):
            events.append("clip")
            return [[torch.zeros(1, 2, 4), {}]]

    class FakeVAE:
        def encode(self, frames):
            events.append(("vae_enc", int(frames.shape[0])))
            t = 1 if frames.shape[0] == 1 else remake.frames_to_latents(int(frames.shape[0]))
            return torch.zeros(1, 24, t, 30, 30)

        def decode(self, z):
            events.append("vae_dec")
            return torch.zeros(1, 209, 32, 32, 3)

    class FakeAudioVAE:
        def encode(self, wav):
            events.append("audio_enc")
            return torch.zeros(1, 32, 2, 207)

    class FakeGuider:
        def __init__(self, m):
            self.m = m

        def set_conds(self, c):
            pass

        def sample(self, noise, samples, sampler, sigmas, **kw):
            events.append("sample")
            return samples

    class FakeNested:
        def __init__(self, tensors):
            self._t = tuple(tensors)

        def unbind(self):
            return self._t

    monkeypatch.setattr(remake, "_CACHE", remake.collections.OrderedDict())
    monkeypatch.setattr(remake.refgen, "_encode_views_shared_prefix", lambda *a, **k: None)
    monkeypatch.setattr(remake.comfy.model_management, "intermediate_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(remake.comfy.nested_tensor, "NestedTensor", FakeNested)
    monkeypatch.setattr(remake.comfy.sample, "fix_empty_latent_channels", lambda m, s: s)
    monkeypatch.setattr(remake.comfy.utils, "ProgressBar", lambda n: types.SimpleNamespace(update=lambda _: None))
    monkeypatch.setattr(remake.node_helpers, "conditioning_set_values", lambda c, v: c)
    monkeypatch.setattr(remake.io, "NodeOutput", lambda *a, **k: (a, k))
    monkeypatch.setattr(remake.ui, "PreviewText", lambda t: t)
    monkeypatch.setattr(remake, "_resize", lambda img, w, h, m="lanczos": (events.append("resize"), img)[1])
    monkeypatch.setattr(remake, "_stretch", lambda img, w, h: img)
    monkeypatch.setitem(sys.modules, "comfy.audio", types.ModuleType("comfy.audio"))
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_custom_sampler", types.SimpleNamespace(Guider_Basic=FakeGuider))
    monkeypatch.setitem(sys.modules, "latent_preview", types.SimpleNamespace(prepare_callback=lambda *a, **k: None))

    class FakeSampler:
        pass

    model, clip, vae, audio_vae = FakeModel(), FakeClip(), FakeVAE(), FakeAudioVAE()
    sampler = FakeSampler()
    source = torch.zeros(209, 32, 32, 3)
    ref1 = torch.zeros(1, 32, 32, 3)
    sigmas = torch.tensor(remake.SCHEDULES["swap"])
    prompt = "window one\n---\nwindow two"

    # First run: stages strictly as Video VAE -> Audio VAE (1 silent encode reused!) -> CLIP -> DiT x2 -> Video VAE decode
    remake.RemakeHoldSampler.execute(
        model, clip, vae, audio_vae, source, prompt, ref1, "", 480, 124, 39, 17,
        0.9, sampler, sigmas, 42, 0, 0,
    )
    first_audio = events.index("audio_enc")
    first_clip = events.index("clip")
    first_sample = events.index("sample")
    last_vae_enc = max(i for i, e in enumerate(events) if isinstance(e, tuple) and e[0] == "vae_enc")
    assert last_vae_enc < first_audio < first_clip < first_sample
    assert events.count("audio_enc") == 1  # silence cached by window length
    assert events.count("sample") == 2
    assert events[-1] == "vae_dec"

    # Second run (full cache hit): skips resize, all encodes, and sampling; only decodes cached master latent
    events.clear()
    remake.RemakeHoldSampler.execute(
        model, clip, vae, audio_vae, source, prompt, ref1, "", 480, 124, 39, 17,
        0.9, sampler, sigmas, 42, 0, 0,
    )
    assert events == ["vae_dec"]


def test_refgen_h3_image_block_views_matches_stock_per_view():
    torch.manual_seed(12)
    dim = 16

    class FakeAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(dim, dim, bias=False)

        def forward(self, h, rope_freqs=None, transformer_options=None):
            return self.proj(h)

    class FakeMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(dim, dim * 2, bias=False)
            self.fc2 = torch.nn.Linear(dim, dim, bias=False)

        def forward(self, h):
            g, u = self.fc1(h).chunk(2, dim=-1)
            return self.fc2(torch.nn.functional.silu(g) * u)

    class FakeBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = torch.nn.RMSNorm(dim)
            self.norm2 = torch.nn.RMSNorm(dim)
            self.attn = FakeAttn()
            self.mlp = FakeMLP()
            self.mods = tuple(torch.randn(4, dim) * 0.2 for _ in range(6))

        def adaln_proj(self, _t):
            return self.mods

    blk = FakeBlock()
    hs_ref = [torch.randn(10, dim), torch.randn(12, dim)]
    hs_new = [h.clone() for h in hs_ref]
    mod_segs = [[(0, 4, 1), (4, 10, 0)], [(0, 5, 1), (5, 12, 2)]]
    vopts_ref = [{}, {}]
    vopts_new = [{}, {}]

    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = blk.adaln_proj(None)
    for v in range(2):
        x = hs_ref[v]
        h = blk.norm1(x)
        for a, b, row in mod_segs[v]:
            h[a:b].mul_(1.0 + scale_msa[row]).add_(shift_msa[row])
        ao = blk.attn(h, rope_freqs=None, transformer_options=vopts_ref[v])
        for a, b, row in mod_segs[v]:
            x[a:b].addcmul_(ao[a:b], gate_msa[row])
        h = blk.norm2(x)
        for a, b, row in mod_segs[v]:
            h[a:b].mul_(1.0 + scale_mlp[row]).add_(shift_mlp[row])
        mo = blk.mlp(h)
        for a, b, row in mod_segs[v]:
            x[a:b].addcmul_(mo[a:b], gate_mlp[row])

    # Run optimized helper (with linear_input_act stubbed to eager swiglu)
    orig_lia = refgen.comfy.ops.linear_input_act
    def fake_lia(linear, inp, act, residual=None, residual_scale=None):
        if act == "swiglu":
            g, u = inp.chunk(2, dim=-1)
            inp = torch.nn.functional.silu(g) * u
        out = linear(inp)
        return out if residual is None else torch.addcmul(residual, out, residual_scale)
    refgen.comfy.ops.linear_input_act = fake_lia
    try:
        refgen._run_h3_image_block_views(blk, hs_new, None, mod_segs, [None, None], vopts_new, 3)
    finally:
        refgen.comfy.ops.linear_input_act = orig_lia

    assert [vo["block_index"] for vo in vopts_new] == [3, 3]
    for v in range(2):
        assert torch.allclose(hs_new[v], hs_ref[v], atol=1e-6)

def test_old_comfyui_floor():
    assert nodes.old_comfyui("0.44.9") == "0.44.9"
    assert nodes.old_comfyui("0.30.0") == "0.30.0"
    assert nodes.old_comfyui("0.45.0") is None
    assert nodes.old_comfyui("0.49.3") is None
    assert nodes.old_comfyui("1.0.0") is None
    assert nodes.old_comfyui("unknown") is None


class _AudioVAE:
    audio_sample_rate = 32000

    def __init__(self):
        self.seen = []

    def encode(self, wav):  # [1, L, 2] -> [1, 32, 2, L / 800], each latent frame the mean of its samples
        self.seen.append(wav.clone())
        frames = wav[0].movedim(-1, 0).reshape(2, -1, 800).mean(-1)
        return frames[None, None].expand(1, 32, 2, frames.shape[-1]).clone()


def test_encode_audio_cuts_and_pads_the_waveform(monkeypatch):
    monkeypatch.setitem(sys.modules, "comfy.audio", types.SimpleNamespace(resample=None))
    monkeypatch.setattr(sys.modules["comfy_extras.nodes_minimax_h3"], "AUDIO_LATENT_FPS", 40, raising=False)
    vae = _AudioVAE()
    # a 3-minute mono track for a 207-latent-frame clip: only the clip's samples reach the VAE
    long = {"waveform": torch.ones(1, 1, 180 * 32000), "sample_rate": 32000}
    z = nodes._encode_audio(vae, long, 207)
    assert z.shape == (1, 32, 2, 207) and vae.seen[-1].shape == (1, 207 * 800, 2)
    # a short track is padded with silence before encoding, so its tail latents encode silence
    short = {"waveform": torch.ones(1, 2, 100 * 800), "sample_rate": 32000}
    z = nodes._encode_audio(vae, short, 120)
    assert z.shape == (1, 32, 2, 120) and float(z[..., 99].min()) == 1.0 and float(z[..., 100:].abs().max()) == 0.0
    # an empty waveform still gives a latent of silence
    empty = {"waveform": torch.zeros(1, 2, 0), "sample_rate": 32000}
    assert nodes._encode_audio(vae, empty, 10).shape == (1, 32, 2, 10)


def test_encode_frames_accepts_2d_and_4d_masks(monkeypatch):
    h3 = sys.modules["comfy_extras.nodes_minimax_h3"]
    monkeypatch.setattr(h3, "AUDIO_LATENT_FPS", 40, raising=False)
    monkeypatch.setattr(h3, "video_latent_t", lambda n: (n - 1) // 4 + 1, raising=False)
    captured = []
    monkeypatch.setattr(encode.comfy.nested_tensor, "NestedTensor", lambda ts: captured.append(ts) or ts)

    class VAE:
        def encode(self, frames):
            n = frames.shape[0]
            return torch.zeros(1, 24, (n - 1) // 4 + 1, frames.shape[1] // 16, frames.shape[2] // 16)

    frames = torch.zeros(22, 64, 64, 3)
    for mask in (torch.ones(64, 64), torch.ones(1, 1, 64, 64), torch.ones(22, 1, 64, 64)):
        captured.clear()
        encode.EncodeFramesAV.execute(frames, VAE(), strength=mask)
        vmask = captured[1][0]
        assert vmask.shape == (1, 1, 6, 4, 4) and float(vmask.min()) == 1.0


def test_region_hires_rejects_a_plain_noise_mask():
    class Nested:
        is_nested = True

        def __init__(self, *ts):
            self.tensors = ts

    z = torch.zeros(1, 24, 6, 4, 4)
    latent = {"samples": Nested(z, torch.zeros(1, 32, 2, 10))}
    footage = dict(latent, noise_mask=torch.ones(1, 1, 6, 4, 4))
    try:
        encode.RegionHiRes.execute(latent, footage)
    except ValueError as e:
        assert "plain mask" in str(e)
    else:
        raise AssertionError("a plain noise_mask should stop with a clear error")


def test_claude_key_file_drops_a_bom(tmp_path, monkeypatch):
    key = tmp_path / "anthropic_api_key.txt"
    key.write_bytes("\ufeffsk-ant-test\n".encode("utf-8"))
    monkeypatch.setattr(llm_claude, "key_file", lambda: str(key))
    assert llm_claude._file_key() == "sk-ant-test"
    key.write_bytes("sk-ant-test\r\n".encode("utf-16"))  # PowerShell 5's echo > file
    assert llm_claude._file_key() == "sk-ant-test"
    monkeypatch.setattr(llm_claude, "key_file", lambda: str(tmp_path))  # a folder, not a file
    assert llm_claude._file_key() is None
    monkeypatch.setattr(llm_claude, "key_file", lambda: str(key))
    for extra in ("sk-ant-abc\n# my key\n", "sk-ant abc", "s\x00k\x00-\x00a\x00"):
        key.write_bytes(extra.encode("utf-8"))
        try:
            llm_claude._file_key()
        except llm_claude.ClaudeError as e:
            assert "only the key" in str(e), extra
        else:
            raise AssertionError("a key file with more than the key should say so: %r" % extra)
    key.write_bytes(b"\x93sk-ant\x94")  # cp1252 quotes: not UTF-8
    monkeypatch.setattr(llm_claude, "key_file", lambda: str(key))
    try:
        llm_claude._file_key()
    except llm_claude.ClaudeError as e:
        assert "UTF-8" in str(e)
    else:
        raise AssertionError("an undecodable key file should say so")


def test_claude_price_follows_the_answering_model():
    assert llm_claude._price("claude-sonnet-5-5") == llm_claude.PRICES["claude-sonnet-5-5"]
    assert llm_claude._price("claude-sonnet-5-5-20260715") == llm_claude.PRICES["claude-sonnet-5-5"]
    assert llm_claude._price("claude-sonnet-5") is None
    assert llm_claude._price(None) is None


def test_remake_prompt_cancel_skips_every_window_not_yet_sent(monkeypatch):
    mm = remake_prompt.comfy.model_management
    flag = {"set": False}

    class Interrupted(BaseException):
        pass

    def throw():  # ComfyUI's: raises once and clears the flag
        if flag["set"]:
            flag["set"] = False
            raise Interrupted()

    calls = []

    def write_ir(system, user, images, model, effort, schema=None):
        calls.append(user)
        flag["set"] = True  # the user cancels while window 1 is being written
        return {"user": user}, "usage"

    monkeypatch.setattr(mm, "processing_interrupted", lambda: flag["set"])
    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", throw)
    monkeypatch.setattr(llm_claude, "write_ir", write_ir)
    jobs = [{"i": i, "key": i, "user": "w%d" % i, "images": []} for i in range(6)]
    try:
        remake_prompt.RemakePrompt._write(jobs, "task", nodes.PROVIDERS[0], "claude-opus-5-5", "high", None, 0, 0.0,
                                          0, lambda k: None, lambda *a: None, system="system")
    except Interrupted:
        pass
    else:
        raise AssertionError("the cancel should stop the run")
    assert calls == ["w0"]


def test_content_keys_accept_empty_tensors():
    empty = torch.zeros(1, 2, 0)
    assert remake.fingerprint(empty) != remake.fingerprint(torch.zeros(1, 2, 1))
    assert refgen._image_digest(torch.zeros(1, 0, 4, 3))
    assert nodes._prompt_key("empty", torch.zeros(0, 4, 4, 3))


def test_comfyui_floor_matches_pyproject():
    try:
        import tomllib
    except ImportError:  # Python 3.10
        import tomli as tomllib
    import pathlib
    meta = tomllib.loads((pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    assert meta["tool"]["comfy"]["requires-comfyui"] == ">=" + ".".join(map(str, nodes.MIN_COMFYUI))


def test_remake_prompts_split_on_crlf_and_pins_say_what_they_take():
    assert remake.split_prompts("a\r\n---\r\nb", 2) == ["a", "b"]
    for bad in ("72;230", "72.5"):
        try:
            remake.parse_pins(bad, 2, 300)
        except ValueError as e:
            assert "whole frame numbers" in str(e)
        else:
            raise AssertionError(bad)



def test_detect_cuts_in_chunks_matches_one_pass():
    torch.manual_seed(0)
    frames = torch.cat([torch.full((40, 18, 32, 3), 0.2), torch.full((40, 18, 32, 3), 0.8)]) + 0.01 * torch.rand(80, 18, 32, 3)
    assert remake_prompt.detect_cuts(frames) == [40]


def test_encode_frames_freezes_encoded_silence_without_audio(monkeypatch):
    h3 = sys.modules["comfy_extras.nodes_minimax_h3"]
    monkeypatch.setattr(h3, "AUDIO_LATENT_FPS", 40, raising=False)
    monkeypatch.setattr(h3, "video_latent_t", lambda n: (n - 1) // 4 + 1, raising=False)
    monkeypatch.setitem(sys.modules, "comfy.audio", types.SimpleNamespace(resample=None))
    captured = []
    monkeypatch.setattr(encode.comfy.nested_tensor, "NestedTensor", lambda ts: captured.append(ts) or ts)

    class VAE:
        def encode(self, frames):
            return torch.zeros(1, 24, (frames.shape[0] - 1) // 4 + 1, frames.shape[1] // 16, frames.shape[2] // 16)

    class AudioVAE:  # silence encodes to a latent that isn't zero
        audio_sample_rate = 32000
        seen = []

        def encode(self, wav):
            self.seen.append(wav)
            return torch.full((1, 32, 2, wav.shape[1] // 800), 0.5)

    audio_vae = AudioVAE()
    encode.EncodeFramesAV.execute(torch.zeros(22, 64, 64, 3), VAE(), audio_vae=audio_vae)
    aud = captured[0][1]
    assert float(aud.min()) == 0.5 and float(audio_vae.seen[0].abs().max()) == 0.0
    captured.clear()
    encode.EncodeFramesAV.execute(torch.zeros(22, 64, 64, 3), VAE())  # no audio VAE: the empty latent, as before
    assert float(captured[0][1].abs().max()) == 0.0


def test_ref_ir_sections_run_to_the_next_known_header():
    p = ("subject_definitions:\n<Picture 1> is the first frame of [Shot 1].\n\nsummary:\nA short test.\n\n"
         "detailed_description:\nA cinematic look.\nNote:\n" + "word " * 350 + "<Picture 1>.\n\noverall_soundscape:\nWind.")
    warnings = ref_ir.lint(p, 5.0, 0, "effects & ambience, no music", [])
    assert not any("detailed_description is" in w for w in warnings), warnings


def test_remake_prompt_describes_a_short_shot_to_its_last_frame():
    msg = remake_prompt.user_message("swap (people)", "idea", 0, 1, 0, 30, 30, [], [], False)
    assert "to 00:01.208 in window time" in msg  # frame 29 at 24 fps, not the padded window's 00:03.708
