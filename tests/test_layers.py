"""The backward passes against numbers from small nudges."""
import numpy as np
import pytest

from senet_p.layers import GhostTrace, layer_norm, layer_norm_backward


def nudge_gradient(f, z, eps=1e-6):
    g = np.zeros_like(z)
    for i in np.ndindex(z.shape):
        up, down = z.copy(), z.copy()
        up[i] += eps
        down[i] -= eps
        g[i] = (f(up) - f(down)) / (2 * eps)
    return g


@pytest.mark.parametrize("ghosts", [0, 3])
def test_backward_matches_nudges(ghosts):
    rng = np.random.default_rng(0)
    z, d = rng.normal(size=(4, 7)), rng.normal(size=(4, 7))
    trace = GhostTrace(fade=3000)
    if ghosts:
        trace.add(rng.normal(3, 1, (4, ghosts)))
    zh, var = trace.norm(z)
    assert np.allclose(trace.backward(d, zh, var), nudge_gradient(lambda q: (trace.norm(q)[0] * d).sum(), z), atol=1e-6)


def test_an_empty_trace_is_plain_layer_norm():
    z = np.random.default_rng(1).normal(size=(3, 5))
    for a, b in zip(GhostTrace(3000).norm(z), layer_norm(z)):
        assert np.array_equal(a, b)
    zh, var = layer_norm(z)
    assert np.array_equal(GhostTrace(3000).backward(z, zh, var), layer_norm_backward(z, zh, var))


def test_the_trace_keeps_the_others_still_and_then_fades():
    """Cut a loud, silent-to-the-outside neuron: with the trace the others hardly move, without it they jump."""
    rng = np.random.default_rng(2)
    z = rng.normal(size=(16, 20))
    z[:, 0] = -40 + rng.normal(size=16)
    before, after_cut = layer_norm(z)[0][:, 1:], layer_norm(z[:, 1:])[0]
    trace = GhostTrace(fade=10)
    trace.add(z[:, :1])
    assert np.abs(trace.norm(z[:, 1:])[0] - before).max() < 0.05 < 1 < np.abs(after_cut - before).max()
    for _ in range(200):
        trace.step()
    assert trace.count == 0
