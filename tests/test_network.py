"""What the network promises, checked on made-up patterns. No download."""
import numpy as np
import pytest

from senet_p import PRESETS, ChangingInputs, RigidNetwork, SenetP
from senet_p.data import synthetic
from senet_p.experiment import run

IMAGES, LABELS = synthetic()


def new_stream(seed=0, rounds=1):
    return ChangingInputs(IMAGES, LABELS, seed, rounds)


@pytest.fixture(scope="module")
def trained():
    """One visit to each of the three situations, then back to the first: 4,000 steps."""
    net, stream = SenetP(PRESETS["small"], seed=0), new_stream(rounds=2)
    history = []
    for i, (situation, meaning) in enumerate(stream.schedule[:40]):
        if i == 30:
            before = {k: net.W1[net.owner == k].copy() for k in (1, 2)}
        hits = sum(int((net.learn(*(b := stream.batch(situation, meaning))) == b[1]).sum()) for _ in range(100))
        history.append((situation, net.selector.current, hits / 1600))
    return net, history, before, stream


def test_it_learns_and_recognises_a_set_that_returns(trained):
    net, history, *_ = trained
    sets = [h[1] for h in history]
    assert [sets[9], sets[19], sets[29], sets[39]] == [0, 1, 2, 0]
    assert len(net.selector.sets) == 3
    assert min(h[2] for h in history[35:]) > 0.9


def test_each_new_set_gets_its_own_neurons(trained):
    net, *_ = trained
    grown = [(layer, k) for _, kind, layer, k in net.events if kind == "grow"]
    assert grown == [(1, 40), (2, 10), (1, 40), (2, 10)]
    assert set(net.owner) == {0, 1, 2}


def unchanged(net, before, k):
    return [any(np.array_equal(row, old) for old in before[k]) for row in net.W1[net.owner == k]]


def test_neurons_of_resting_sets_do_not_change(trained):
    """The heart of the memory: a resting set's neurons may be pruned, but the ones that stay are left as they were."""
    net, _, before, _ = trained
    kept = unchanged(net, before, 1)
    assert len(kept) > 20 and all(kept)


def test_known_flaw_the_set_just_left_is_disturbed(trained):
    """Until the selector notices the change, about 14 steps, the last set's neurons are trained on the wrong inputs.
    Listed under known limits in the README. If this test fails, someone repaired it: update the README."""
    net, _, before, _ = trained
    assert not any(unchanged(net, before, 2))


def test_neurons_read_their_whole_list_and_nothing_else(trained):
    net, *_ = trained
    s = net.selector.current
    assert (net.mask[net.owner == s] == net.selector.sets[s]).all()
    assert not net.W1[~net.mask].any()


def test_pruning_shrinks_and_keeps_every_array_in_step(trained):
    net, *_ = trained
    n1, n2 = net.neurons
    pruned = [sum(k for _, kind, layer, k in net.events if kind == "prune" and layer == q) for q in (1, 2)]
    assert (n1, n2) == (120 - pruned[0], 64 - pruned[1]) and min(pruned) > 0
    assert net.W1.shape == net.mask.shape == (n1, 196) and net.W2.shape == (n2, n1) and net.W3.shape == (10, n2)
    assert len(net.b1) == len(net.owner) == len(net.use[0].mean) == net.use[0].record.shape[1] == n1
    assert len(net.b2) == len(net.use[1].mean) == net.use[1].record.shape[1] == n2
    assert min(np.bincount(net.owner)) >= net.c.floor and net.lost.sum() == pruned[0]


def test_no_neuron_is_judged_in_its_grace_period():
    net, stream = SenetP(PRESETS["small"], seed=1), new_stream(1)
    for situation, meaning in stream.schedule[:4]:
        for _ in range(100):
            net.learn(*stream.batch(situation, meaning))
    assert net.neurons == (40, 44) and not net.events


def test_without_pruning_nothing_is_removed():
    net = SenetP(PRESETS["small"].but(prune=False), seed=0)
    r = run(net, new_stream(), never_seen=False)
    assert net.neurons == (120, 64) and all(e[1] == "grow" for e in r["events"])


def test_predict_changes_nothing(trained):
    net, history, _, stream = trained
    x, _ = stream.batch(0, np.arange(10))
    before = [a.copy() for a in (net.W1, net.W2, net.W3, net.b1, net.b2, net.b3)]
    a, b = net.predict(x), net.predict(x)
    assert np.array_equal(a, b)
    assert all(np.array_equal(p, q) for p, q in zip(before, (net.W1, net.W2, net.W3, net.b1, net.b2, net.b3)))


def test_the_same_seed_gives_the_same_run():
    a, b = (run(SenetP(PRESETS["small"], seed=3), new_stream(3), never_seen=False) for _ in range(2))
    assert a["hits_per_block"] == b["hits_per_block"] and a["events"] == b["events"]


def test_the_rigid_rival_keeps_its_size_and_learns():
    net = RigidNetwork(PRESETS["rigid-34x46"], seed=0)
    r = run(net, new_stream(), never_seen=False)
    assert net.neurons == (34, 46) and r["hits_per_block"][9] > 1440
