import pytest

from minimax_h3_pro import image_prompt


@pytest.mark.parametrize("ratio", image_prompt.RATIOS)
@pytest.mark.parametrize("mp", [4.0, 16.0])
def test_canvas_multiples_and_area(ratio, mp):
    w, h = image_prompt.canvas(ratio, mp)
    assert w % image_prompt.GRID == 0
    assert h % image_prompt.GRID == 0
    rw, rh = (int(x) for x in ratio.split(":"))
    assert abs((w / h) - (rw / rh)) < 0.05
    assert abs((w * h / 1e6) - mp) / mp < 0.06


def test_scaled_rounds_to_grid_with_floor():
    assert image_prompt.scaled(2688, 1504, 2.0) == (5376, 3008)
    assert image_prompt.scaled(32, 32, 0.1) == (32, 32)


def test_user_message_fixed_vs_auto():
    auto_msg = image_prompt.user_message("Input: {}", "  a lighthouse at dusk  ", image_prompt.AUTO)
    assert auto_msg == "Input: a lighthouse at dusk"

    fixed_msg = image_prompt.user_message("Input: {}", "a lighthouse at dusk", "16:9")
    assert "fixed at 16:9" in fixed_msg


def test_parse_reply_handles_think_and_fences():
    clean = '{"expanded_caption": "Long caption here.", "aspect_ratio": "16:9"}'
    assert image_prompt.parse_reply(clean) == {"expanded_caption": "Long caption here.", "aspect_ratio": "16:9"}

    wrapped = '<think>picking 3:2</think>\n```json\n{"expanded_caption": "A harbor.", "aspect_ratio": "3:2"}\n```'
    assert image_prompt.parse_reply(wrapped) == {"expanded_caption": "A harbor.", "aspect_ratio": "3:2"}

    assert image_prompt.parse_reply("no json at all") is None
    assert image_prompt.parse_reply('{"aspect_ratio": "1:1"}') is None


def test_lint_flags_short_caption_and_canvas_words():
    warnings = image_prompt.lint("A 4K portrait in 16:9 aspect ratio at 1920x1080 resolution.")
    joined = "\n".join(warnings)
    assert "H3-Image was trained on captions" in joined
    assert "canvas words" in joined

    good = " ".join("lighthouse" for _ in range(80))
    assert image_prompt.lint(good) == []
