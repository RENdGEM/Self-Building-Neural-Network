"""The input selector: which inputs say something about the label right now, and have we seen this set before?

It sees inputs and labels only. Nobody tells it which situation is in use or when it changes.
"""
from __future__ import annotations

import numpy as np

UNKNOWN = -1


class RunningStats:
    """Fading per-class statistics of every input. `keep` is the share of the past that survives one batch."""

    def __init__(self, n_inputs: int, n_classes: int, keep: float):
        self.keep = keep
        self.class_sum = np.zeros((n_inputs, n_classes))
        self.square_sum = np.zeros(n_inputs)
        self.class_count = np.zeros(n_classes)
        self.count_sq = 0.0

    def update(self, class_sum: np.ndarray, square_sum: np.ndarray, class_count: np.ndarray, batch: int) -> None:
        self.class_sum = self.keep * self.class_sum + class_sum
        self.square_sum = self.keep * self.square_sum + square_sum
        self.class_count = self.keep * self.class_count + class_count
        self.count_sq = self.keep ** 2 * self.count_sq + batch

    def f_value(self) -> np.ndarray:
        """Per input: variance between the class means over variance within the classes.

        About 1 when the input says nothing about the class, much larger when it does."""
        total = self.class_count.sum()
        mean = self.class_sum.sum(1) / total
        ok = self.class_count > 0.5
        between = ((self.class_sum[:, ok] / self.class_count[ok] - mean[:, None]) ** 2 * self.class_count[ok]).sum(1) / total
        within = np.maximum(self.square_sum / total - mean ** 2 - between, 1e-6)
        return (between / (len(self.class_count) - 1)) / (within * self.count_sq / total ** 2)


class InputSelector:
    """Switches useless inputs off and remembers sets of useful ones.

    `on`       which inputs are switched on now
    `current`  the number of the recognised set, or UNKNOWN
    `sets`     one row of booleans per stored set: the inputs on its list
    """

    WARM_UP = 20          # batches before anything is switched off
    MAX_SETS = 8
    PATIENCE = 40         # bad batches in a row before the present set is given up
    SETTLED = 60          # batches a set must have been in use before its record is improved
    YOUNG = 150           # a set seen for fewer batches than this is on trial

    def __init__(self, n_inputs: int, n_classes: int, *, strong: float = 4.0, weak: float = 1.5, match: float = 0.85,
                 margin: float = 0.15, slow: float = 0.95, fast: float = 0.8):
        self.n_classes, self.strong, self.weak, self.match, self.margin = n_classes, strong, weak, match, margin
        self.slow_stats = RunningStats(n_inputs, n_classes, slow)    # about 20 batches: which inputs are useful
        self.fast_stats = RunningStats(n_inputs, n_classes, fast)    # about 5 batches: which stored set is this
        self.on = np.ones(n_inputs, bool)
        self.steady = np.zeros(n_inputs)                             # how steadily an input has been useful, 0 to 1
        self.profile = np.zeros((0, n_inputs))                       # per set: long-run F value of every input
        self.level = np.zeros(0)                                     # per set: F its strong inputs reach when in use
        self.age = np.zeros(0)                                       # per set: batches it has been improved for
        self.sets = np.zeros((0, n_inputs), bool)
        self.current, self.held, self.bad, self.batches = UNKNOWN, 0, 0, 0

    def list_of_current(self) -> np.ndarray | None:
        return self.sets[self.current] if self.current >= 0 else None

    def observe(self, x: np.ndarray, y: np.ndarray) -> int | None:
        """Take in one batch of raw inputs and labels. Returns the number of a set that was dropped, else None."""
        batch = len(x)
        one_hot = np.zeros((batch, self.n_classes))
        one_hot[np.arange(batch), y] = 1
        new = x.T @ one_hot, (x ** 2).sum(0), one_hot.sum(0), batch
        self.slow_stats.update(*new)
        self.fast_stats.update(*new)
        self.batches += 1
        if self.batches <= self.WARM_UP:
            return None

        f_slow, f_fast = self.slow_stats.f_value(), self.fast_stats.f_value()
        useful = f_slow > self.strong
        self.steady += 0.03 * (useful - self.steady)
        steady = self.steady > 0.9
        best, dropped = self.current, None

        if len(self.profile):
            best, dropped, fit, need, score = self._recognise(f_fast)
        self.held = self.held + 1 if best == self.current else 0
        self.current = best

        if best >= 0 and self.held > self.SETTLED and fit[best] > need[best]:      # in use and doing well: improve its record
            self.age[best] += 1
            rate = max(1 / self.age[best], 5e-4)
            self.profile[best] += rate * (f_slow - self.profile[best])
            self.level[best] += max(rate, 0.002) * (score[best] - self.level[best])
        if best < 0 and self.batches % 20 == 0 and steady.sum() >= 8 and len(self.profile) < self.MAX_SETS:
            self._store(steady, f_slow, f_fast)

        self.sets = self.profile > np.where(self.age > self.YOUNG, self.weak, self.strong)[:, None]
        now = self.sets[self.current] if self.current >= 0 else useful
        if now.sum() >= 4:
            self.on = now.copy()
        return dropped

    def _recognise(self, f_fast):
        """Judge every stored set as a whole. Stay with the present one until another explains the last few batches
        clearly better, or the present one has failed for PATIENCE batches."""
        core = self.profile > self.strong
        score = np.where(core, f_fast, 0).sum(1) / np.maximum(core.sum(1), 1)
        fit = (score - 1) / np.maximum(self.level - 1, 0.2)
        need = self.match - 0.2 * (self.age < self.YOUNG)            # a set on trial gets more slack
        best, old, winner = self.current, self.current, int(fit.argmax())
        self.bad = 0 if best >= 0 and fit[best] > need[best] else self.bad + 1
        if winner != best and fit[winner] > self.match and (best < 0 or fit[winner] > fit[best] + self.margin):
            best, self.bad = winner, 0
        elif self.bad > self.PATIENCE:
            best = UNKNOWN
        dropped = None
        if old >= 0 and best != old and self.age[old] < self.YOUNG:  # it was a false start: forget it
            keep = np.arange(len(self.profile)) != old
            self.profile, self.level, self.age = self.profile[keep], self.level[keep], self.age[keep]
            fit, need, score = fit[keep], need[keep], score[keep]
            best -= best > old
            self.current, dropped = UNKNOWN, old
        return best, dropped, fit, need, score

    def _store(self, steady, f_slow, f_fast) -> None:
        """A steady choice of inputs that no stored set explains becomes a new set, unless it is nearly an old one."""
        overlap = [(steady & c).sum() / (steady | c).sum() for c in self.profile > self.strong] if len(self.profile) else [0]
        if max(overlap) < 0.55:
            self.profile = np.vstack([self.profile, f_slow])
            self.level = np.append(self.level, 1 + 0.85 * (f_fast[steady].mean() - 1))
            self.age = np.append(self.age, 1.0)
            self.current, self.held = len(self.profile) - 1, 0
