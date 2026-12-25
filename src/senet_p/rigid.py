"""The rival: same selector, same learning rule, fixed size. A lead only counts against this."""
from __future__ import annotations

import numpy as np

from .config import RigidConfig
from .layers import layer_norm, layer_norm_backward
from .network import softmax_error
from .selector import InputSelector
from .surprise import Surprise


class RigidNetwork:
    def __init__(self, config: RigidConfig = RigidConfig(), seed: int = 0):
        self.c = c = config
        sizes = (c.n_inputs, *c.hidden, c.n_classes)
        weights = np.random.default_rng([seed, 2])
        self.W = [weights.normal(0, np.sqrt(2.0 / i), (o, i)).astype(np.float32) for i, o in zip(sizes, sizes[1:])]
        self.b = [np.zeros(o, np.float32) for o in sizes[1:]]
        self.selector = InputSelector(c.n_inputs, c.n_classes)
        self.surprise = Surprise(c.surprise_out, c.surprise_hidden)
        self.steps, self.multiply_adds, self.events = 0, 0.0, []

    @property
    def neurons(self) -> tuple[int, int]:
        return self.c.hidden

    @property
    def weights_stored(self) -> int:
        return sum(w.size for w in self.W)

    def _forward(self, x):
        z1, v1 = layer_norm(x @ self.W[0].T + self.b[0])
        h1 = np.maximum(z1, 0)
        z2, v2 = layer_norm(h1 @ self.W[1].T + self.b[1])
        h2 = np.maximum(z2, 0) * self.c.gain
        return z1, v1, h1, z2, v2, h2, h2 @ self.W[2].T + self.b[2]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._forward(x * self.selector.on)[-1].argmax(1)

    def learn(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        c, raw = self.c, x
        x = x * self.selector.on
        z1, v1, h1, z2, v2, h2, o = self._forward(x)
        h, n2 = c.hidden
        self.multiply_adds += 3 * len(x) * (int(self.selector.on.sum()) * h + h * n2 + c.n_classes * n2)
        self.multiply_adds += c.n_inputs * (4 * len(x) + 22 + 60)
        d3, loss = softmax_error(o, y)
        d2 = layer_norm_backward((d3 @ self.W[2]) * c.gain * (z2 > 0), z2, v2)
        d1 = layer_norm_backward((d2 @ self.W[1]) * (z1 > 0), z1, v1)
        grads = [d1.T @ x, d2.T @ h1, d3.T @ h2]
        out, hidden = self.surprise.factors(loss)
        for layer, (g, d) in enumerate(zip(grads, (d1, d2, d3))):
            lr = c.lr * (out if layer == 2 else hidden)
            self.W[layer] -= lr * (g + c.weight_decay * self.W[layer])
            self.b[layer] -= lr * d.sum(0)
        self.selector.observe(raw, y)
        self.steps += 1
        return o.argmax(1)
