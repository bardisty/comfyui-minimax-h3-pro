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
    assert race.clock(59.96) == "1:00"


def test_describe_and_verdict():
    stock = _laps("stock", 213.0, 8, 27.0, 26.6)
    pro = _laps("H3 Pro", 112.0, 8, 19.0, 13.3)
    assert race.describe(stock) == "stock: 8 steps in 3:33 (first step 27.0 s, then 26.6 s/step)"
    assert race.verdict(stock, pro) == "H3 Pro sampled 2.0x faster than stock per step after the first (1.9x in total)"
    assert race.verdict(pro, stock) == race.verdict(stock, pro)
    assert race.describe(_laps("a", 60.0, 1)) == "a: 1 step in 1:00"


def test_verdict_compares_per_step_when_step_counts_differ():
    a = _laps("a", 300.0, 30)
    b = _laps("b", 40.0, 8)
    assert race.verdict(a, b) == "b sampled 2.0x faster per step than a (they ran different step counts)"


def test_verdict_ranks_by_steady_steps_not_the_first_step():
    # a went first and paid the model load on step 1, so b has the faster total but the slower steps
    a = _laps("a", 100.0, 8, 30.0, 10.0)
    b = _laps("b", 95.0, 8, 11.0, 12.0)
    assert race.verdict(a, b) == "a sampled 1.2x faster than b per step after the first (b had the faster total, 1:35 against 1:40)"
    assert race.verdict(_laps("a", 80.0, 8, 10.0, 10.0), _laps("b", 81.0, 8, 10.0, 10.2)) == \
        "a and b sampled at about the same speed"


def test_stopwatch_replaces_an_upstream_stopwatch(monkeypatch):
    class Model:
        def __init__(self, wrappers=None):
            self.wrappers = dict(wrappers or {})

        def clone(self):
            return Model(self.wrappers)

        def remove_wrappers_with_key(self, kind, key):
            self.wrappers.pop((kind, key), None)

        def add_wrapper_with_key(self, kind, key, wrapper):
            self.wrappers.setdefault((kind, key), []).append(wrapper)

    once = Model()
    once.add_wrapper_with_key(race.comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, race.KEY, "upstream")
    monkeypatch.setattr(race.io, "NodeOutput", lambda *args, **kwargs: args)
    model, laps = race.Stopwatch.execute(once, " pro ")
    assert laps.label == "pro"
    assert [len(w) for w in model.wrappers.values()] == [1]
    assert once.wrappers[(race.comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, race.KEY)] == ["upstream"]


def test_verdict_with_about_the_same_total():
    # faster steps, but the totals print the same (a paid more of the model load on its first step)
    a = _laps("a", 100.4, 8, 30.4, 10.0)
    b = _laps("b", 99.6, 8, 15.6, 12.0)
    assert race.verdict(a, b) == "a sampled 1.2x faster than b per step after the first (about the same in total)"


def test_describe_a_fast_model():
    laps = _laps("fast model", 0.9, 20, 0.2, 0.037)
    assert race.describe(laps) == "fast model: 20 steps in 0.9 s (first step 0.2 s, then 0.04 s/step)"


def test_verdict_with_a_zero_step_time():
    assert race.verdict(_laps("a", 0.001, 8, 0.001, 0.0), _laps("b", 1.0, 8, 0.2, 0.1)) is None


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
    rgba = race.side_by_side(a, torch.ones((5, 64, 96, 4)), "a", "b")
    assert rgba.shape == (5, 64 + bar, 192, 3)
