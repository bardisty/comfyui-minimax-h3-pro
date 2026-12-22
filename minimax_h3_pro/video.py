"""Video to 24 fps: brings any clip to H3's frame rate, which ComfyUI has no node for.

It picks the frame nearest to each 24 fps frame by the time it was filmed. Phones change the time between frames as the
light changes, and spacing such a clip evenly would let speech and picture drift apart, by a second in a ten-second clip
that starts at 30 fps and ends at 20.
"""

import collections
import copy
from fractions import Fraction

from comfy_api.latest import InputImpl, Types, io, ui

from .encode import is_24_fps

CATEGORY = "MiniMax H3 Pro"
FPS = 24


def frame_times(video):
    """Seconds from the first frame to each frame of a video file, read without decoding it. None for a video that isn't a
    file (its frames are evenly spaced) or whose timestamps can't be read."""
    if not isinstance(video, InputImpl.VideoFromFile):
        return None
    import av
    start, duration = video.get_active_trim_window()
    with av.open(video.get_stream_source(), mode="r") as container:
        stream = next((s for s in container.streams if s.type == "video"), None)
        tick = stream.time_base if stream else None
        if not tick:
            return None
        # the same bounds as ComfyUI's decoder, which skips a file's lead-in and whatever a trim cuts off
        first, last = int(start / tick), int((start + duration) / tick)
        stamps = sorted(p.pts for p in container.demux(stream)
                        if p.pts is not None and not p.is_discard and p.pts >= first and (not duration or p.pts < last))
    return [float((s - stamps[0]) * tick) for s in stamps] or None


def is_uneven(times):
    """Whether a frame is more than half a 24 fps frame from where even spacing would put it."""
    if len(times) < 3:
        return False
    step = times[-1] / (len(times) - 1)
    return max(abs(t - i * step) for i, t in enumerate(times)) > 0.5 / FPS


def frames_at_24(times, duration):
    """The index of the frame nearest to each 24 fps frame of a clip that lasts `duration` seconds. Between two equally
    near frames the earlier one wins, so that 60 fps always drops frames in the same pattern."""
    picks, i = [], 0
    for slot in range(max(1, round(duration * FPS))):
        t = slot / FPS
        while i + 1 < len(times) and abs(times[i + 1] - t) < abs(times[i] - t) - 1e-6:
            i += 1
        picks.append(i)
    return picks


def _decode(video, picks):
    """The file's components with only the picked frames -> (components, how many frames the decoder gave). ComfyUI's
    decoder hands over one frame at a time, so a dropped frame never takes memory. Ten seconds of 1080p at 60 fps would
    take 15 GB."""
    uses, seen = collections.Counter(picks), 0

    class Picked(type(video)):
        def _decode_frames(self, *args, **kwargs):
            nonlocal seen
            for frame in super()._decode_frames(*args, **kwargs):
                for _ in range(uses[seen]):
                    yield frame
                seen += 1

    picked = copy.copy(video)
    picked.__class__ = Picked
    return picked.get_components(), seen


def to_24_fps(video):
    """-> (the video at 24 fps, report). A video that already is comes back as the same object, not decoded."""
    file_rate, times = float(video.get_frame_rate()), frame_times(video)
    if times is not None and len(times) < 2:
        times = None
    uneven = times is not None and is_uneven(times)
    # the last frame shows for as long as the one before it; a trimmed part can run at another rate than its file
    duration = 2 * times[-1] - times[-2] if times else None
    rate = len(times) / duration if times else file_rate
    if is_24_fps(rate) and is_24_fps(file_rate) and not uneven:
        return video, "already 24 fps, passed through unchanged"

    components = None
    if times:
        picks = frames_at_24(times, duration)
        components, count = _decode(video, picks)
        if count == len(times):
            images = components.images
        else:  # the decoder skipped damaged frames, or a newer ComfyUI decodes another way: space what it gives evenly
            components, uneven, rate = None, False, file_rate
    if components is None:
        components = video.get_components()
        count = len(components.images)
        if not count:
            raise ValueError("this video has no frames")
        picks = frames_at_24([i / rate for i in range(count)], count / rate)
        images = components.images[picks]
    alpha = components.alpha
    result = InputImpl.VideoFromComponents(
        Types.VideoComponents(images=images, audio=components.audio, frame_rate=Fraction(FPS), metadata=components.metadata,
                              alpha=alpha[picks] if alpha is not None and len(alpha) == count else None),
        bit_depth=video.get_bit_depth(), color_space=video.get_color_space(),
        chroma_subsampling=video.get_chroma_subsampling())

    info = "uneven frame rate, %.4g fps on average, to 24 fps" % rate if uneven else "%.4g fps to 24 fps" % rate
    info += ": %d frames became %d, %.3f s" % (count, len(picks), len(picks) / FPS)
    if rate < FPS - 1:
        info += "\n- the clip has fewer than 24 frames a second, so some repeat and motion can look choppy"
    return result, info


class VideoTo24(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ProVideoTo24",
            display_name="Video to 24 fps (H3 Pro)",
            category=CATEGORY,
            search_aliases=["minimax h3 pro", "frame rate", "convert fps", "30 fps", "60 fps", "phone video", "resample"],
            description="Brings a clip to 24 fps, the only rate H3 works at, by picking the frame filmed nearest to each 24 fps "
                        "frame. The speed, the length and the sound stay the same, also for phone clips whose frame rate "
                        "varies. A clip that's already 24 fps passes through untouched. Put it right after Load Video.",
            inputs=[io.Video.Input("video", tooltip="The clip from Load Video, at any frame rate.")],
            outputs=[io.Video.Output(tooltip="The clip at 24 fps, for Get Video Components, or for Save Video to keep a "
                                             "converted copy.")],
        )

    @classmethod
    def execute(cls, video) -> io.NodeOutput:
        result, info = to_24_fps(video)
        return io.NodeOutput(result, ui=ui.PreviewText(info))


NODES = [VideoTo24]
