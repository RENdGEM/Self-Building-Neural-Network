"""SENET-P: a small network that grows neurons for each new input set and prunes the idle ones.

    x (196) -> selector -> hidden 1 -> layer norm, relu -> hidden 2 -> layer norm with ghost trace, relu, gain -> labels

The life of one step, in `learn`:

    1. choose    which first-layer neurons work now (those of the recognised set, or all of them on a draft)
    2. forward   predict; the prediction is scored before anything is learned
    3. backward  plain gradient descent, step sizes set by the surprise rule
    4. select    update the input statistics, recognise the set in use
    5. grow      every 20 steps: neurons for a new set, connections for inputs that joined a set's list
    6. prune     every 100 steps: remove neurons that were of little use in every situation of the last cycle
"""
from __future__ import annotations

import numpy as np

from .config import SenetConfig
from .layers import GhostTrace, layer_norm, layer_norm_backward
from .selector import UNKNOWN, InputSelector
from .surprise import Surprise

FREE = -1


def softmax_error(o: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Gradient of the mean cross-entropy at the outputs, and the loss itself."""
    rows = np.arange(len(y))
    p = np.exp(o - o.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    p[rows, y] -= 1
    return p / len(y), float(-np.log(np.maximum(1 + p[rows, y], 1e-9)).mean())


class Usefulness:
    """How much each neuron of one layer takes part.

    Score: (output x gradient)^2, a first-order guess of how much the loss would move if the neuron went silent.
    It is averaged over about 100 steps, written down every 100 steps, and a neuron is judged by its BEST entry in
    the last `memory` checks. A neuron that is idle now but was useful for an earlier set is therefore kept.
    """

    KEEP = 0.99

    def __init__(self, n: int, memory: int):
        self.memory = memory
        self.mean, self.age, self.seen, self.born = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        self.record = np.full((memory, n), np.nan)

    def update(self, who: np.ndarray, output: np.ndarray, gradient: np.ndarray) -> None:
        self.mean[who] += (1 - self.KEEP) * (((output * gradient) ** 2).mean(0) - self.mean[who])
        self.age[who] += 1
        self.seen[who] += 1

    def write_down(self, check: int) -> None:
        unbiased = self.mean / (1 - self.KEEP ** np.maximum(self.age, 1))
        self.record[check % self.memory] = np.where(self.seen >= 50, unbiased, np.nan)
        self.seen[:] = 0

    def add(self, k: int, step: int) -> None:
        self.mean, self.age, self.seen = (np.append(v, np.zeros(k)) for v in (self.mean, self.age, self.seen))
        self.born = np.append(self.born, np.full(k, float(step)))
        self.record = np.hstack([self.record, np.full((self.memory, k), np.nan)])

    def keep_only(self, keep: np.ndarray) -> None:
        self.mean, self.age, self.seen, self.born = (v[keep] for v in (self.mean, self.age, self.seen, self.born))
        self.record = self.record[:, keep]


class Draft:
    """A copy of the first layer as it was before unknown inputs arrived.

    While the inputs are unknown every neuron may learn and may read every line. When the set is known, the neurons
    that belong to other sets get their old weights back from here."""

    def __init__(self, net: "SenetP", others: np.ndarray):
        self.w1, self.b1, self.w2, self.mask = net.W1.copy(), net.b1.copy(), net.W2.copy(), net.mask.copy()
        self.others = others

    def restore(self, net: "SenetP") -> None:
        o = self.others
        i = np.flatnonzero(o)
        net.W1[i], net.mask[i], net.b1[i] = self.w1[o], self.mask[o], self.b1[o]
        net.W2[:len(self.w2), i] = self.w2[:, o]

    def keep_only(self, keep1: np.ndarray, keep2: np.ndarray) -> None:
        self.w1, self.b1, self.w2 = self.w1[keep1], self.b1[keep1], self.w2[np.ix_(keep2, keep1)]
        self.others, self.mask = self.others[keep1], self.mask[keep1]


class SenetP:
    def __init__(self, config: SenetConfig = SenetConfig(), seed: int = 0):
        self.c = c = config
        h1, h2 = c.start_hidden
        weights = np.random.default_rng([seed, 2])
        self._new_weights = np.random.default_rng([seed, 3])
        self._scale1, self._scale2 = np.sqrt(2.0 / c.n_inputs), np.sqrt(2.0 / h1)
        self.W1 = weights.normal(0, self._scale1, (h1, c.n_inputs)).astype(np.float32)
        self.W2 = weights.normal(0, self._scale2, (h2, h1)).astype(np.float32)
        self.W3 = weights.normal(0, np.sqrt(2.0 / h2), (c.n_classes, h2)).astype(np.float32)
        self.b1, self.b2, self.b3 = (np.zeros(n, np.float32) for n in (h1, h2, c.n_classes))
        self.mask = np.ones((h1, c.n_inputs), bool)          # which inputs each first-layer neuron reads
        self.owner = np.full(h1, FREE)                       # which input set each first-layer neuron belongs to
        self.lost = np.zeros(InputSelector.MAX_SETS + 1, int)  # per set: neurons pruned so far. They are not replaced
        self.selector = InputSelector(c.n_inputs, c.n_classes)
        self.surprise = Surprise(c.surprise_out, c.surprise_hidden)
        self.use = [Usefulness(h1, c.memory), Usefulness(h2, c.memory)]
        self.ghost = GhostTrace(c.ghost_fade)
        self.draft: Draft | None = None
        self.steps = 0
        self.multiply_adds = 0.0
        self.events: list[tuple] = []                        # (step, "grow" or "prune", layer, how many)

    # ---------------------------------------------------------------- what a user calls

    @property
    def neurons(self) -> tuple[int, int]:
        return len(self.W1), len(self.W2)

    @property
    def weights_stored(self) -> int:
        return int(self.mask.sum()) + self.W2.size + self.W3.size

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Labels for a batch of raw inputs, with the neurons of the set in use. Changes nothing."""
        x = x * self.selector.on
        working = (self.mask & self.selector.on).any(1)
        if self._set_is_ready():
            working &= self.owner == self.selector.current
        a = np.flatnonzero(working)
        h1 = np.maximum(layer_norm(x @ self.W1[a].T + self.b1[a])[0], 0)
        h2 = np.maximum(self.ghost.norm(h1 @ self.W2[:, a].T + self.b2)[0], 0) * self.c.gain
        return (h2 @ self.W3.T + self.b3).argmax(1)

    def learn(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """One batch. Returns the predictions made BEFORE learning from it, so accuracy is always on unseen images."""
        c, raw = self.c, x
        x = x * self.selector.on

        # 1. choose the first-layer neurons that work, and those that may learn
        working = (self.mask & self.selector.on).any(1)
        learning = self._choose(working)
        a = np.flatnonzero(working)

        # 2. forward
        z1, v1 = layer_norm(x @ self.W1[a].T + self.b1[a])
        h1 = np.maximum(z1, 0)
        w2 = self.W2[:, a]
        raw2 = h1 @ w2.T + self.b2
        z2, v2 = self.ghost.norm(raw2)
        h2 = np.maximum(z2, 0) * c.gain
        o = h2 @ self.W3.T + self.b3
        guess = o.argmax(1)
        self._count(len(x), a)

        # 3. backward
        d3, loss = softmax_error(o, y)
        g2 = d3 @ self.W3                                      # gradient at the outputs of layer 2
        d2 = self.ghost.backward(g2 * c.gain * (z2 > 0), z2, v2)
        g1 = d2 @ w2                                           # gradient at the outputs of layer 1
        d1 = layer_norm_backward(g1 * (z1 > 0), z1, v1)
        if c.prune:
            self.use[0].update(a, h1, g1 * len(x))
            self.use[1].update(np.arange(len(self.W2)), h2, g2 * len(x))
        self._update(x, h1, h2, a, d1, d2, d3, loss, learning)

        # 4. select
        dropped = self.selector.observe(raw, y)
        if dropped is not None:                                # a set was a false start: its neurons are free again
            o = self.owner
            self.owner = np.where(o == dropped, FREE, o - (o > dropped))
            self.lost = np.append(np.delete(self.lost, dropped), 0)

        # 5. grow, 6. prune
        if self.steps % c.tick == c.tick - 1:
            self._grow()
            self._read_the_whole_list()
        self.steps += 1
        self.ghost.step()
        if c.prune and self.steps % c.prune_every == 0:
            self._prune(raw2)
        return guess

    # ---------------------------------------------------------------- 1. who works, who learns

    def _set_is_ready(self) -> bool:
        s = self.selector.current
        return s != UNKNOWN and (self.owner == s).sum() + self.lost[s] >= self.c.ready * self.c.start_hidden[0]

    def _choose(self, working: np.ndarray) -> np.ndarray | None:
        """Changes `working` in place. Returns which neurons may learn, or None for all that work."""
        s = self.selector.current
        if self._set_is_ready():
            working &= self.owner == s
            if self.draft is not None:
                self.draft.restore(self)
                self.draft = None
            return None
        if self.c.draft and (self.owner != FREE).any():        # unknown inputs: everyone learns, on a draft
            if self.draft is None:
                self.draft = Draft(self, (self.owner != FREE) & (self.owner != s))
                self.mask[:] = True
            return np.ones(len(self.W1), bool)
        return (self.owner == FREE) | (self.owner == s)

    # ---------------------------------------------------------------- 3. learning

    def _update(self, x, h1, h2, a, d1, d2, d3, loss, learning) -> None:
        c, wd = self.c, self.c.weight_decay
        g1, g2, g3 = d1.T @ x, d2.T @ h1, d3.T @ h2
        out, hidden = self.surprise.factors(loss)
        lr_out, lr = c.lr * out, c.lr * hidden
        k = np.ones((len(a), 1), bool) if learning is None else learning[a][:, None]
        self.W1[a] -= lr * (g1 * k + wd * self.W1[a] * k) * self.mask[a]
        self.b1[a] -= lr * (d1 * k.T).sum(0)
        self.W2[:, a] -= lr * (g2 + wd * self.W2[:, a])
        self.b2 -= lr * d2.sum(0)
        self.W3 -= lr_out * (g3 + wd * self.W3)
        self.b3 -= lr_out * d3.sum(0)

    # ---------------------------------------------------------------- 5. growth

    def _grow(self) -> None:
        """The first time a set is recognised it gets neurons of its own. The first set takes the start neurons."""
        c, s, wanted = self.c, self.selector.current, self.selector.list_of_current()
        if s == UNKNOWN:
            return
        held = int((self.owner == s).sum()) + int(self.lost[s])
        if held >= c.start_hidden[0]:
            return
        free = np.flatnonzero(self.owner == FREE)
        if len(free):
            self.owner[free] = s
            self.mask[free] &= wanted
            self.W1[free] *= self.mask[free]
            return
        owner, k, old_n = self.owner, c.start_hidden[0] - held, len(self.W1)
        self._add_first(k, s, wanted)
        others = np.flatnonzero(owner != s)
        if len(others):                                        # start as copies of the neurons that fit the new set best
            if self.draft is not None:                         # those that learned most about it on the draft
                worth = ((self.W1[others] * wanted) ** 2).sum(1) * (self.W2[:, others] ** 2).sum(0)
                source = others[np.argsort(-worth)][:k]
            else:                                              # or the neurons of the most similar set
                sets = self.selector.sets
                near = max(np.unique(owner[others]), key=lambda t: (sets[t] & wanted).sum() / (sets[t] | wanted).sum())
                source = np.resize(np.flatnonzero(owner == near), k)
            new = np.arange(old_n, old_n + k)[:len(source)]
            shared = self.mask[source] & self.mask[new]        # inputs both read keep the learned weight
            self.W1[new] = np.where(shared, self.W1[source], self.W1[new])
            self.b1[new] = self.b1[source]
            self.W2[:, new] = self.W2[:, source]
        if self.draft is not None:
            self.draft.restore(self)
            self.draft = None
        if c.grow_second and held == 0:
            self._add_second(c.grow_second)

    def _add_first(self, k: int, s: int, wanted: np.ndarray) -> None:
        w = self._new_weights.normal(0, self._scale1, (k, self.c.n_inputs)).astype(np.float32)
        self._new_weights.random(k)                            # unused; keeps the numbers of the published runs
        self.W1 = np.vstack([self.W1, w * wanted])
        self.mask = np.vstack([self.mask, np.tile(wanted, (k, 1))])
        self.b1 = np.append(self.b1, np.zeros(k, np.float32))
        self.W2 = np.ascontiguousarray(np.hstack([self.W2, np.zeros((len(self.W2), k), np.float32)]))
        self.owner = np.append(self.owner, np.full(k, s))
        self.use[0].add(k, self.steps)
        self.events.append((self.steps, "grow", 1, k))

    def _add_second(self, k: int) -> None:
        """New second-layer neurons read everything and say nothing yet: their outgoing weights start at zero."""
        w = self._new_weights.normal(0, self._scale2, (k, len(self.W1))).astype(np.float32)
        self._new_weights.random(k)                            # unused, as above
        self.W2 = np.vstack([self.W2, w])
        self.b2 = np.append(self.b2, np.zeros(k, np.float32))
        self.W3 = np.ascontiguousarray(np.hstack([self.W3, np.zeros((len(self.W3), k), np.float32)]))
        self.use[1].add(k, self.steps)
        self.events.append((self.steps, "grow", 2, k))

    def _read_the_whole_list(self) -> None:
        """A set's list of useful inputs gets longer while the set is in use. Its neurons follow the list: inputs that
        join are read from now on, starting at weight zero, and inputs that leave are cut."""
        s = self.selector.current
        mine = np.flatnonzero(self.owner == s)
        if s == UNKNOWN or not len(mine):
            return
        wanted = self.selector.list_of_current()
        self.W1[mine] *= wanted
        self.mask[mine] = wanted

    # ---------------------------------------------------------------- 6. pruning

    def _idle(self, layer: int) -> np.ndarray:
        """Neurons whose best score of the last cycle is under a tenth of their group's average best score.

        The group is the input set a neuron belongs to in layer 1, and the whole layer in layer 2."""
        c, use, n = self.c, self.use[layer], self.neurons[layer]
        group = self.owner if layer == 0 else np.zeros(n, int)
        judged = np.flatnonzero((use.born <= self.steps - c.prune_every * c.grace) & (group != FREE)
                                & (~np.isnan(use.record)).any(0))
        best = np.zeros(n)
        if len(judged):
            best[judged] = np.nanmax(use.record[:, judged], 0)
        idle = []
        for g in np.unique(group[judged]):
            m = judged[group[judged] == g]
            low = m[best[m] < c.idle_below * best[m].mean()]
            idle += list(low[np.argsort(best[low])][:max(0, len(m) - c.floor)])
        return np.array(sorted(idle, key=lambda i: best[i])[:max(1, int(c.max_share * n))], int)

    def _prune(self, raw2: np.ndarray) -> None:
        check = self.steps // self.c.prune_every - 1
        gone = []
        for layer in (0, 1):
            self.use[layer].write_down(check)
            gone.append(self._idle(layer))
            if len(gone[layer]):
                self.events.append((self.steps, "prune", layer + 1, len(gone[layer])))
        if not len(gone[0]) + len(gone[1]):
            return
        if len(gone[1]) and self.c.ghost_fade:
            self.ghost.add(raw2[:, gone[1]])
        self.lost += np.bincount(self.owner[gone[0]], minlength=len(self.lost))
        keep1, keep2 = (np.setdiff1d(np.arange(n), g) for n, g in zip(self.neurons, gone))
        self.W1, self.mask, self.b1, self.owner = self.W1[keep1], self.mask[keep1], self.b1[keep1], self.owner[keep1]
        self.W2, self.b2 = np.ascontiguousarray(self.W2[np.ix_(keep2, keep1)]), self.b2[keep2]
        self.W3 = np.ascontiguousarray(self.W3[:, keep2])
        self.use[0].keep_only(keep1)
        self.use[1].keep_only(keep2)
        if self.draft is not None:
            self.draft.keep_only(keep1, keep2)

    # ---------------------------------------------------------------- cost

    def _count(self, batch: int, a: np.ndarray) -> None:
        """Multiply-adds of one step: forward, backward and update cost 3 per connection and image. The selector and
        the usefulness scores are charged too."""
        first = int((self.mask[a] & self.selector.on).sum())
        n2, n_in = len(self.W2), self.c.n_inputs
        self.multiply_adds += 3 * batch * (first + len(a) * n2 + self.c.n_classes * n2)
        self.multiply_adds += n_in * (4 * batch + 22 + 60)
        if self.c.prune:
            self.multiply_adds += 2 * batch * (len(a) + n2)
