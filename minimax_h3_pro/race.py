"""Speed race: time two samplers from inside the sampling call and put their renders side by side.

ComfyUI picks its own order for independent branches, so stopwatch nodes placed before and after a sampler would also
time whatever else the executor schedules in between (loaders, the other branch's decode and save). Stopwatch instead
wraps the model's sampling call, which measures only that model's denoising steps, whatever runs around it.
"""

import time

import torch

import comfy.model_management
import comfy.patcher_extension
from comfy_api.latest import io, ui

CATEGORY = "MiniMax H3 Pro"
KEY = "h3pro_stopwatch"
StopwatchType = io.Custom("H3PRO_STOPWATCH")


class Laps:
    """The last sampling timed through one Stopwatch. `first` is the first step on its own: with dynamic VRAM loading,
    ComfyUI moves the model's weights onto the GPU during that step. `steady` is the mean of the steps after it."""

    def __init__(self, label):
        self.label = label
        self.sampling = None
        self.steps = None
        self.first = None
        self.steady = None


def sampler_sample_wrapper(laps):
    """A SAMPLER_SAMPLE wrapper, called as wrapper(executor, guider, sigmas, extra_args, callback, noise, latent_image,
    denoise_mask, disable_pbar). The sampler calls `callback` once after each step, so wrapping it marks the steps."""
    def wrapper(executor, guider, sigmas, extra_args, callback, *args, **kwargs):
        marks = []

        def step_done(*a, **k):
            comfy.model_management.synchronize()
            marks.append(time.perf_counter())
            if callback is not None:
                return callback(*a, **k)

        comfy.model_management.synchronize()
        start = time.perf_counter()
        out = executor(guider, sigmas, extra_args, step_done, *args, **kwargs)
        comfy.model_management.synchronize()
        laps.sampling = time.perf_counter() - start
        laps.steps = len(sigmas) - 1
        laps.first = laps.steady = None
        if len(marks) == laps.steps >= 2:
            laps.first = marks[0] - start
            laps.steady = (marks[-1] - marks[0]) / (laps.steps - 1)
        return out
    return wrapper


def clock(seconds):
    seconds = round(seconds, 1)
    if seconds < 60:
        return "%.1f s" % seconds
    m, s = divmod(round(seconds), 60)
    return "%d:%02d" % (m, s)


def steps(n):
    return "%d step%s" % (n, "" if n == 1 else "s")


def describe(laps):
    if laps.sampling is None:
        return "- %s: not timed (no sampler ran with this Stopwatch's model in this run)" % laps.label
    line = "%s: %s in %s" % (laps.label, steps(laps.steps), clock(laps.sampling))
    if laps.steady is not None:
        line += " (first step %s, then %s s/step)" % (clock(laps.first),
                                                      ("%.2f" if laps.steady < 1 else "%.1f") % laps.steady)
    return line


def _per_step(laps):
    return laps.steady if laps.steady is not None else laps.sampling / laps.steps


def verdict(a, b):
    """Ranks the runs by time per step after the first, which is the same whichever run went first: the first step
    also moves the model onto the GPU, and that falls mostly on the run ComfyUI happens to start with."""
    if a.sampling is None or b.sampling is None or not a.steps or not b.steps or min(a.sampling, b.sampling) <= 0:
        return None
    fast, slow = sorted((a, b), key=_per_step)
    if _per_step(fast) <= 0:
        return None
    ratio = _per_step(slow) / _per_step(fast)
    if round(ratio, 1) <= 1.0:
        return "%s and %s sampled at about the same speed" % (a.label, b.label)
    if a.steps != b.steps:
        return "%s sampled %.1fx faster per step than %s (they ran different step counts)" % (
            fast.label, ratio, slow.label)
    if fast.steady is None or slow.steady is None:
        return "%s sampled %.1fx faster than %s" % (fast.label, ratio, slow.label)
    line = "%s sampled %.1fx faster than %s per step after the first" % (fast.label, ratio, slow.label)
    total = slow.sampling / fast.sampling
    if round(total, 1) == 1.0 or clock(slow.sampling) == clock(fast.sampling):
        return line + " (about the same in total)"
    if total > 1:
        return line + " (%.1fx in total)" % total
    return line + " (%s had the faster total, %s against %s)" % (slow.label, clock(slow.sampling), clock(fast.sampling))


def caption(text, width, height):
    """A white-on-black title strip, [height, width, 3] in 0-1."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (width, height), (16, 16, 16))
    draw = ImageDraw.Draw(img)
    def font_at(size):
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # Pillow before 10.1 has one fixed-size default font
            return ImageFont.load_default()

    size = max(12, int(height * 0.5))
    font = font_at(size)
    while size > 12 and draw.textlength(text, font=font) > width * 0.94:
        size -= 2
        font = font_at(size)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)  # no anchor: the bitmap font ignores it
    draw.text(((width - (right - left)) / 2 - left, (height - (bottom - top)) / 2 - top), text, fill=(240, 240, 240),
              font=font)
    return torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).view(height, width, 3).float() / 255.0


def side_by_side(frames_a, frames_b, title_a, title_b):
    if frames_a.shape[1:3] != frames_b.shape[1:3]:
        raise ValueError("the two renders differ in size (%dx%d and %dx%d); race them on the same canvas" % (
            frames_a.shape[2], frames_a.shape[1], frames_b.shape[2], frames_b.shape[1]))
    n = min(frames_a.shape[0], frames_b.shape[0])
    h, w = frames_a.shape[1:3]
    bar = max(32, round(h / 16) * 2)
    out = frames_a.new_empty((n, bar + h, 2 * w, 3))
    for i, (frames, title) in enumerate(((frames_a, title_a), (frames_b, title_b))):
        out[:, :bar, i * w:(i + 1) * w] = caption(title, w, bar).to(out)
        out[:, bar:, i * w:(i + 1) * w] = frames[:n, ..., :3]
    return out


class Stopwatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProStopwatch",
            display_name="Stopwatch (H3 Pro)",
            category=CATEGORY,
            search_aliases=["minimax h3 pro", "timer", "benchmark", "speed", "race", "compare"],
            description="Times the sampler that uses this model, step by step, from inside the sampling call. It "
                        "doesn't change the model's math. If several samplers use the model, it keeps the last one. "
                        "Connect the stopwatch output to Race Results.",
            inputs=[io.Model.Input("model", tooltip="Any model, last in the chain right before the guider."),
                    io.String.Input("label", default="stock", tooltip="The name Race Results shows for this run.")],
            outputs=[io.Model.Output(tooltip="The same model, timed. Connect it to the guider (BasicGuider)."),
                     StopwatchType.Output(display_name="stopwatch", tooltip="To Race Results.")],
        )

    @classmethod
    def execute(cls, model, label) -> io.NodeOutput:
        laps = Laps(label.strip() or "run")
        m = model.clone()
        m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, KEY)  # a Stopwatch upstream
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, KEY, sampler_sample_wrapper(laps))
        return io.NodeOutput(m, laps)


class RaceResults(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProRaceResults",
            display_name="Race Results (H3 Pro)",
            category=CATEGORY,
            search_aliases=["minimax h3 pro", "timer", "benchmark", "speed", "race", "compare", "side by side"],
            is_output_node=True,
            description="Reports the sampling times two Stopwatches measured and which run was faster, and puts the two "
                        "renders side by side with their times above them.",
            inputs=[StopwatchType.Input("stopwatch_a", tooltip="The first run's Stopwatch."),
                    io.Image.Input("frames_a", tooltip="The first run's decoded frames."),
                    StopwatchType.Input("stopwatch_b", tooltip="The second run's Stopwatch."),
                    io.Image.Input("frames_b", tooltip="The second run's decoded frames.")],
            outputs=[io.Image.Output(display_name="side_by_side",
                                     tooltip="Both renders side by side, each under a strip with its label and time."),
                     io.String.Output(display_name="report", tooltip="The times and the speedup, as text.")],
        )

    @classmethod
    def execute(cls, stopwatch_a, frames_a, stopwatch_b, frames_b) -> io.NodeOutput:
        lines = [describe(stopwatch_a), describe(stopwatch_b)]
        line = verdict(stopwatch_a, stopwatch_b)
        if line:
            lines.append(line)
        if frames_a.shape[0] != frames_b.shape[0]:
            lines.append("- the renders have %d and %d frames; the side-by-side keeps the first %d" % (
                frames_a.shape[0], frames_b.shape[0], min(frames_a.shape[0], frames_b.shape[0])))

        def title(laps):
            if laps.sampling is None:
                return laps.label
            return "%s: %s for %s" % (laps.label, clock(laps.sampling), steps(laps.steps))

        report = "\n".join(lines)
        return io.NodeOutput(side_by_side(frames_a, frames_b, title(stopwatch_a), title(stopwatch_b)), report,
                             ui=ui.PreviewText(report))


NODES = [Stopwatch, RaceResults]
