"""Layer norm, forward and backward, and the ghost trace that removed neurons leave in it."""
from __future__ import annotations

import numpy as np

EPS = 1e-5


def layer_norm(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalise each row. Returns the normalised rows and the variance that the backward pass needs."""
    mean = z.mean(1, keepdims=True)
    var = z.var(1, keepdims=True)
    return (z - mean) / np.sqrt(var + EPS), var


def layer_norm_backward(d: np.ndarray, zh: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Gradient at the input of `layer_norm`, from the gradient `d` at its output `zh`."""
    return (d - d.mean(1, keepdims=True) - zh * (d * zh).mean(1, keepdims=True)) / np.sqrt(var + EPS)


class GhostTrace:
    """What removed neurons leave behind in the layer norm.

    A neuron can be silent and still hold most of the layer's variance. Cutting it at a stroke makes every other
    neuron jump. So the removed neurons stay in the mean and the variance as three numbers (how many, their sum,
    their sum of squares), and those three fade away with the time constant `fade`, in steps.
    """

    def __init__(self, fade: float):
        self.fade = fade
        self.count, self.total, self.squares = 0, 0.0, 0.0

    def add(self, z_removed: np.ndarray) -> None:
        """z_removed: rows are images, columns are the removed neurons, values before the layer norm."""
        self.count += z_removed.shape[1]
        self.total += float(z_removed.sum(1).mean())
        self.squares += float((z_removed ** 2).sum(1).mean())

    def step(self) -> None:
        if not self.count:
            return
        keep = np.exp(-1.0 / self.fade)
        self.count, self.total, self.squares = self.count * keep, self.total * keep, self.squares * keep
        if self.count < 1e-3:
            self.count, self.total, self.squares = 0, 0.0, 0.0

    def norm(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.count:
            return layer_norm(z)
        n = z.shape[1] + self.count
        mean = (z.sum(1, keepdims=True) + self.total) / n
        var = ((z ** 2).sum(1, keepdims=True) + self.squares) / n - mean ** 2
        return (z - mean) / np.sqrt(var + EPS), var

    def backward(self, d: np.ndarray, zh: np.ndarray, var: np.ndarray) -> np.ndarray:
        if not self.count:
            return layer_norm_backward(d, zh, var)
        n = zh.shape[1] + self.count
        return (d - d.sum(1, keepdims=True) / n - zh * (d * zh).sum(1, keepdims=True) / n) / np.sqrt(var + EPS)
