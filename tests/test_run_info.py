"""The status dot on a node's report comes from web/run_info.js: warnings are lines starting with "- " (plus a few
phrases), so every warning a node writes has to start that way to show amber instead of green."""

import pathlib
import re

JS = (pathlib.Path(__file__).resolve().parents[1] / "web" / "run_info.js").read_text(encoding="utf-8")


def _regex(name):
    m = re.search(r"const %s =\s*/(.+)/(\w*);" % name, JS)
    flags = (re.I if "i" in m.group(2) else 0) | (re.M if "m" in m.group(2) else 0)
    return re.compile(m.group(1), flags)


ERROR_RE, WARN_RE = _regex("ERROR_RE"), _regex("WARN_RE")


def classify(text):
    return "error" if ERROR_RE.search(text) else "warn" if WARN_RE.search(text) else "ok"


def test_report_warnings_show_amber():
    for text in [
        "image to video, first frame locked\n- the prompt was written for first and last frame, but only "
        "first_frame is connected here; connect the same frames as on Context-IR Prompt",
        "image to video\n- lock_first_frame is on, but only last_frame is connected, so nothing is locked",
        "image to video, first frame locked\n- drive_audio is 4.10 s; padded with silence to the clip's 5.17 s",
        "2560x1440, first frame locked, audio frozen\n- first_frame is 1024x768, resized to 2560x1440; connect "
        "Hi-Res Size's hires_first_frame to keep the photo's detail",
        "2016x1152, 1.5x the 1344x768 canvas\n- first_frame is only canvas-sized, so the hi-res keyframe gets no extra detail",
        "2560x1440, first frame free, audio frozen\n- last_frame is connected, but pass 1's conditioning has no last "
        "frame to replace, so it isn't used",
        "first frame + 2 references (<Picture 1> to <Picture 3>)\n- the prompt cites up to <Picture 4>, but 3 images "
        "are connected",
        "124 frames\n- audio is 3.00 s; padded with silence to the video's 5.17 s",
        "the preview replaces 100% of the footage\n- the strength mask covers the whole frame",
        "1 window, 124 frames (5.2s) at 864x480, 17-frame latent hold at each join:\n#1: frames 0-123, seed 0, "
        "no hold, new from frame 0 [rendered]\n- Picture 1 is 1024x768, another shape than the 1280x720 shot",
        "A (stock): 8 steps in 1:32\n- B (H3 Pro): not timed (no sampler ran with this Stopwatch's model in this run)",
        "writing is off (enabled, or the switch wired to it, is false), so the nodes after this one are skipped; turn it on to write the prompt and render",
        "auto: fast blocks\n- INT8 attention and Sol-Attn need ComfyUI's comfy_kitchen package, which isn't installed or failed to import; only the fast blocks run",
        "auto: fast blocks\n- INT8 attention and Sol-Attn need CUDA 13 or newer, but PyTorch is built for CUDA 12.8; update PyTorch to a cu130 or newer build (only the fast blocks run)",
        "auto: fast blocks\n- INT8 attention and Sol-Attn are unavailable on this setup (HIP extension not built); only the fast blocks run",
        "auto: fast (INT8)\n- Sol-Attn needs ComfyUI 0.47 or newer; running dense INT8",
    ]:
        assert classify(text) == "warn", text


def test_identity_scores():
    assert classify("view_1 front portrait        identity vs photo: -0.123") == "error"
    assert classify("view_1 front portrait        identity vs photo: 0.214") == "error"
    assert classify("view_1 front portrait        identity vs photo: no face found") == "error"
    assert classify("view_1 front portrait        identity vs photo: 0.512") == "warn"
    assert classify("view_1 front portrait        identity vs photo: 0.812") == "ok"


def test_missing_sections_show_red():
    assert classify("3 references\n- missing section(s): Subject") == "error"
    assert classify("3 windows\n- #2 empty section(s): Motion") == "error"
    assert classify("3 references\n- empty section(s), so the prompt is incomplete: Style") == "error"


def test_plain_reports_stay_green():
    for text in [
        "image to video, first frame locked\ndrive_audio 6.45 s, locked",
        "2560x1440, first frame locked, audio frozen",
        "124 frames, padded to 124 with the last frame",
        "3 windows, 294 frames (12.2s) at 640x480, 17-frame latent hold at each join:\n#1: frames 0-123, seed 0, "
        "no hold, new from frame 0 [rendered]",
        "auto: fast (INT8 + Sol-Attn)",
        "dense int8: fast (INT8)",
    ]:
        assert classify(text) == "ok", text
