"""Video to 24 fps picks frames by the time they were filmed, so a phone clip with an uneven frame rate stays in sync."""

import pathlib
import types
from fractions import Fraction

import pytest
import torch

from minimax_h3_pro import encode, video

UNEVEN = pathlib.Path(__file__).resolve().parents[1] / ".github" / "comfyui-compat" / "uneven_30_to_20_fps.mp4"


def even(rate, seconds):
    return [i / rate for i in range(round(rate * seconds))]


@pytest.mark.parametrize("rate, seconds", [(30, 10), (30000 / 1001, 10), (60, 6), (50, 6), (25, 8), (120, 3), (15, 6), (24, 5)])
def test_every_frame_is_the_nearest_one(rate, seconds):
    times = even(rate, seconds)
    picks = video.frames_at_24(times, len(times) / rate)
    assert len(picks) == round(len(times) / rate * 24) and picks == sorted(picks)
    for slot, pick in enumerate(picks):
        assert abs(times[pick] - slot / 24) <= min(abs(t - slot / 24) for t in times) + 1e-6


def test_common_rates_drop_frames_in_a_regular_pattern():
    def steps(rate):
        picks = video.frames_at_24(even(rate, 5), 5)
        return [b - a for a, b in zip(picks, picks[1:])]

    assert set(steps(24)) == {1} and set(steps(48)) == {2}
    assert steps(30)[:8] == [1, 1, 2, 1, 1, 1, 2, 1]  # every fifth frame
    assert steps(60)[:6] == [2, 3, 2, 3, 2, 3]


def test_an_uneven_clip_stays_in_sync():
    times = even(30, 5) + [5 + t for t in even(20, 5)]  # daylight, then a dark room
    assert video.is_uneven(times) and not video.is_uneven(even(30, 10)) and not video.is_uneven([0.0, 0.5])
    picks = video.frames_at_24(times, 10)
    assert max(abs(times[p] - slot / 24) for slot, p in enumerate(picks)) <= 0.5 / 20 + 1e-6
    spaced_evenly = video.frames_at_24([i / 25 for i in range(250)], 10)
    assert max(abs(times[p] - slot / 24) for slot, p in enumerate(spaced_evenly)) > 0.9  # what the node avoids


def test_errors_name_the_node():
    assert encode.is_24_fps(24000 / 1001) and not encode.is_24_fps(25)
    with pytest.raises(ValueError, match="put Video to 24 fps right after Load Video"):
        encode.check_fps(30)


class File:
    """What the node uses of ComfyUI's VideoFromFile. Each decoded frame is a picture filled with its own number."""
    alpha, damaged = None, 0

    def __init__(self, path, frames, rate, trim=(0.0, 0.0)):
        self.path, self.frames, self.rate, self.trim, self.held = path, frames, rate, trim, 0

    get_stream_source = lambda self: str(self.path)
    get_active_trim_window = lambda self: self.trim
    get_frame_rate = lambda self: self.rate
    get_bit_depth = lambda self: 10
    get_color_space = lambda self: "HLG"
    get_chroma_subsampling = lambda self: "420"

    def _decode_frames(self, *args):
        for i in range(self.frames - self.damaged):
            yield torch.full((2, 2, 3), float(i))

    def get_components(self):
        images = torch.stack(list(self._decode_frames("container", "stream")))
        File.most_held = len(images)
        return types.SimpleNamespace(images=images, audio="the sound", metadata={"a": 1}, alpha=self.alpha)


@pytest.fixture
def comfy_video(monkeypatch):
    built = {}

    def from_components(components, **kwargs):
        built.update(kwargs, **vars(components))
        return built

    monkeypatch.setattr(video, "InputImpl", types.SimpleNamespace(VideoFromFile=File, VideoFromComponents=from_components))
    monkeypatch.setattr(video, "Types", types.SimpleNamespace(VideoComponents=lambda **k: types.SimpleNamespace(**k)))
    return built


def numbers(images):
    return images[:, 0, 0, 0].int().tolist()


def test_a_file_is_converted_by_its_timestamps(comfy_video):
    pytest.importorskip("av")
    out, info = video.to_24_fps(File(UNEVEN, 50, Fraction(1500, 59)))
    assert info == "uneven frame rate, 25 fps on average, to 24 fps: 50 frames became 48, 2.000 s"
    assert out["frame_rate"] == 24 and out["audio"] == "the sound" and out["metadata"] == {"a": 1}
    assert (out["bit_depth"], out["color_space"], out["chroma_subsampling"]) == (10, "HLG", "420")
    assert numbers(out["images"])[24] == 30  # one second in is frame 30, the first of the slower half
    assert File.most_held == 48  # a dropped frame is never kept in memory


def test_a_trimmed_file_uses_only_its_part(comfy_video):
    pytest.importorskip("av")
    # the last second holds the 20 slower frames
    _, info = video.to_24_fps(File(UNEVEN, 20, Fraction(1500, 59), trim=(1.0, 1.0)))
    assert info.startswith("20 fps to 24 fps: 20 frames became 24, 1.000 s\n- the clip has fewer than 24 frames a second")


def test_a_part_at_another_rate_than_its_file_is_converted(comfy_video):
    pytest.importorskip("av")
    # the first second runs at 30 fps, in a file that says it averages 24
    _, info = video.to_24_fps(File(UNEVEN, 30, Fraction(24), trim=(0.0, 1.0)))
    assert info == "30 fps to 24 fps: 30 frames became 24, 1.000 s"


def test_damaged_frames_fall_back_to_even_spacing(comfy_video, monkeypatch):
    pytest.importorskip("av")
    monkeypatch.setattr(File, "damaged", 3)
    out, info = video.to_24_fps(File(UNEVEN, 50, Fraction(25)))
    assert "25 fps to 24 fps: 47 frames became 45" in info and len(out["images"]) == 45


def test_a_24_fps_clip_is_not_even_decoded(comfy_video, monkeypatch):
    monkeypatch.setattr(video, "frame_times", lambda clip: even(24000 / 1001, 5))
    clip = File("knight.mp4", 119, Fraction(24000, 1001))
    clip.get_components = lambda: pytest.fail("decoded a clip that needs no change")
    assert video.to_24_fps(clip) == (clip, "already 24 fps, passed through unchanged")


def test_frames_from_other_nodes_are_converted_too(comfy_video):
    class Components:  # Create Video's output: no file, so no timestamps
        get_frame_rate = lambda self: Fraction(30)
        get_bit_depth = lambda self: 8
        get_color_space = lambda self: "sRGB"
        get_chroma_subsampling = lambda self: None
        get_components = lambda self: types.SimpleNamespace(
            images=torch.arange(60.).reshape(60, 1, 1, 1).expand(60, 2, 2, 3), audio=None, metadata=None,
            alpha=torch.arange(60.).reshape(60, 1, 1, 1))

    out, info = video.to_24_fps(Components())
    assert info == "30 fps to 24 fps: 60 frames became 48, 2.000 s"
    assert numbers(out["images"])[:6] == [0, 1, 2, 4, 5, 6]
    assert out["alpha"].flatten().int().tolist() == numbers(out["images"])
