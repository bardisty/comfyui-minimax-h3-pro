import pytest
import torch

from minimax_h3_pro import race


def _laps(label, sampling, steps, first=None, steady=None):
    laps = race.Laps(label)
    laps.sampling, laps.steps, laps.first, laps.steady = sampling, steps, first, steady
    return laps


def test_wrapper_times_each_step_and_keeps_the_callback():
    laps = race.Laps("pro")
    sigmas = torch.linspace(1, 0, 9)
    previews = []

    def sampler(guider, sigmas, extra_args, callback, noise):
        for i in range(len(sigmas) - 1):
            callback(i)
        return "latent"

    out = race.sampler_sample_wrapper(laps)(sampler, "guider", sigmas, {}, previews.append, "noise")
    assert out == "latent"
    assert previews == list(range(8))
    assert laps.steps == 8
    assert laps.sampling >= laps.first >= 0
    assert laps.steady >= 0


def test_wrapper_without_step_callbacks():
    laps = race.Laps("stock")
    race.sampler_sample_wrapper(laps)(lambda *a: "latent", "guider", torch.linspace(1, 0, 5), {}, None)
    assert laps.steps == 4 and laps.sampling >= 0
    assert laps.first is None and laps.steady is None


def test_clock():
    assert race.clock(41.24) == "41.2 s"
    assert race.clock(238) == "3:58"
    assert race.clock(3600) == "60:00"


def test_describe_and_verdict():
    stock = _laps("stock", 213.0, 8, 27.0, 26.6)
    pro = _laps("H3 Pro", 112.0, 8, 19.0, 13.3)
    assert race.describe(stock) == "stock: 8 steps in 3:33 (first step 27.0 s, then 26.6 s/step)"
    assert race.verdict(stock, pro) == "H3 Pro sampled 1.9x faster than stock (2.0x per step after the first)"
    assert race.verdict(pro, stock) == race.verdict(stock, pro)
    assert race.describe(_laps("a", 60.0, 1)) == "a: 1 step in 1:00"


def test_verdict_compares_per_step_when_step_counts_differ():
    a = _laps("a", 300.0, 30)
    b = _laps("b", 40.0, 8)
    assert race.verdict(a, b) == "b sampled 2.0x faster per step than a (they ran different step counts)"


def test_untimed_run():
    laps = race.Laps("stock")
    assert "not timed" in race.describe(laps)
    assert race.verdict(laps, _laps("pro", 80.0, 8)) is None


def test_side_by_side():
    pytest.importorskip("PIL")
    a = torch.zeros((5, 64, 96, 3))
    b = torch.ones((4, 64, 96, 3))
    out = race.side_by_side(a, b, "stock: 4:00 for 8 steps", "pro: 1:20 for 8 steps")
    bar = out.shape[1] - 64
    assert out.shape == (4, 64 + bar, 192, 3)
    assert float(out[:, bar:, :96].max()) == 0.0
    assert float(out[:, bar:, 96:].min()) == 1.0
    assert float(out[0, :bar].max()) > 0.5  # the caption text
    with pytest.raises(ValueError):
        race.side_by_side(a, torch.zeros((5, 32, 96, 3)), "a", "b")
