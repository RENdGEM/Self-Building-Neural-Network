"""The test world: small images whose useful inputs change, and come back.

196 input lines. In each of three situations 16 lines carry strong pixels and 64 carry faint ones; the rest is noise.
Neighbouring situations share some of their strong lines. A situation lasts 1,000 steps, then the next one comes,
12 rounds in all. Every 100 steps the meaning of the ten labels is reshuffled, so there is always something to learn.
A fourth situation is kept back: it is shown for the first time after the end.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BLOCK, BATCH = 100, 16


@dataclass
class Situation:
    strong: np.ndarray          # input lines with a clear pixel
    strong_pixels: np.ndarray
    faint: np.ndarray           # input lines with a pixel mixed into noise
    faint_pixels: np.ndarray
    share: np.ndarray           # how much of the variance of each faint line is signal, 0.05 to 0.3


class ChangingInputs:
    def __init__(self, images: np.ndarray, labels: np.ndarray, seed: int, rounds: int = 12):
        self.images, self.labels = images, labels
        self.mean, self.std = images.mean(0), images.std(0) + 1e-6
        world, self._draw = (np.random.default_rng([seed, k]) for k in (0, 1))
        n_in = images.shape[1]
        top = np.argsort(-images.var(0))[:100]                     # the 100 pixels that vary most
        spare = world.choice(top, 32, replace=False)               # this and the four draws below are not used. They keep
        lines = world.permutation(n_in)                            # the random numbers of the published runs
        for _ in range(4):
            world.permutation(spare)
        pixel_of = np.concatenate([world.permutation(top), world.permutation(top)])[:n_in]
        c = [lines[8 * i:8 * (i + 1)] for i in range(4)]
        strong = [np.concatenate([c[0], c[2]]), np.concatenate([c[0], c[1]]), np.concatenate([c[1], c[2]]),
                  np.concatenate([np.concatenate(c[:3])[world.choice(24, 8, replace=False)], c[3]])]
        self.situations = []
        for s in strong:
            faint = world.choice(np.setdiff1d(np.arange(n_in), s), 64, replace=False)
            share = world.uniform(0.05, 0.3, 64).astype(np.float32)
            self.situations.append(Situation(s, pixel_of[s], faint, pixel_of[faint], share))
        tasks = [(i // 5, world.permutation(10)) for i in range(15)]
        self.schedule = [tasks[5 * s + int(j)] for _ in range(rounds) for s in range(3) for _ in range(2)
                         for j in world.permutation(5)]
        self.late_labels = [world.permutation(10) for _ in range(5)]

    def batch(self, situation: int, meaning: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = self.situations[situation]
        i = self._draw.integers(0, len(self.images), BATCH)
        x = self._draw.normal(0, 1, (BATCH, self.images.shape[1])).astype(np.float32)
        x[:, s.strong] = self.images[i][:, s.strong_pixels]
        clean = (self.images[i][:, s.faint_pixels] - self.mean[s.faint_pixels]) / self.std[s.faint_pixels]
        x[:, s.faint] = np.sqrt(s.share) * clean + np.sqrt(1 - s.share) * x[:, s.faint]
        return x, meaning[self.labels[i]]

    def blocks(self):
        """The main stream, one (situation, meaning of the labels) per block of 100 steps."""
        return iter(self.schedule)

    def never_seen(self):
        """After the main stream: 1,000 steps of the fourth situation."""
        return ((3, meaning) for meaning in self.late_labels * 2)
