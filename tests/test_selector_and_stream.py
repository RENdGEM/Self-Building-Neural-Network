import numpy as np

from senet_p import ChangingInputs, InputSelector
from senet_p.data import synthetic
from senet_p.surprise import Surprise

IMAGES, LABELS = synthetic()


def test_the_selector_finds_the_useful_lines_without_being_told():
    stream, selector = ChangingInputs(IMAGES, LABELS, seed=0), InputSelector(196, 10)
    for _ in range(600):
        selector.observe(*stream.batch(0, np.arange(10)))
    s = stream.situations[0]
    noise = np.setdiff1d(np.arange(196), np.concatenate([s.strong, s.faint]))
    assert selector.current == 0
    assert selector.on[s.strong].all()
    assert selector.on[noise].mean() < 0.02


def test_situations_overlap_as_described():
    a, b, c, new = (set(s.strong) for s in ChangingInputs(IMAGES, LABELS, seed=5).situations)
    assert [len(s) for s in (a, b, c, new)] == [16] * 4
    assert len(a & b) == len(b & c) == len(a & c) == 8 and not a & b & c
    assert len(new & (a | b | c)) == 8


def test_schedule_visits_and_returns():
    stream = ChangingInputs(IMAGES, LABELS, seed=0)
    order = [s for s, _ in stream.schedule]
    assert len(order) == 360 and order == [s for _ in range(12) for s in (0, 1, 2) for _ in range(10)]


def test_labels_carry_no_trace_of_the_noise_lines():
    """The useless lines really are noise: their class means do not differ more than chance allows."""
    stream = ChangingInputs(IMAGES, LABELS, seed=0)
    s = stream.situations[0]
    noise = np.setdiff1d(np.arange(196), np.concatenate([s.strong, s.faint]))
    x, y = map(np.concatenate, zip(*(stream.batch(0, np.arange(10)) for _ in range(300))))
    means = np.array([x[y == c][:, noise].mean(0) for c in range(10)])
    assert np.abs(means).max() < 0.25


def test_surprise_speeds_the_output_up_and_the_hidden_layers_down():
    rule = Surprise(out=1.5, hidden=-0.618)
    for _ in range(3000):
        calm = rule.factors(0.5)
    out, hidden = rule.factors(2.5)
    assert np.allclose(calm, 1, atol=0.02) and out > 1.5 and hidden < 0.8
    assert max(rule.factors(1e9)) <= 4.24 and min(rule.factors(1e9)) >= 0.236
