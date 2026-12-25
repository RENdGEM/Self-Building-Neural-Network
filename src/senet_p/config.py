"""Every setting of version 1 in one place. The two presets are the networks that were tested."""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class SenetConfig:
    # size
    start_hidden: tuple[int, int] = (40, 44)   # neurons in the two hidden layers at the start
    grow_second: int = 10                      # second-layer neurons added per new input set
    n_inputs: int = 196
    n_classes: int = 10
    # learning
    lr: float = 0.5
    weight_decay: float = 1e-4
    gain: float = 0.7                          # constant factor after the second layer
    surprise_out: float = 1.5                  # exponent of the output layer's step size, 0 switches the rule off
    surprise_hidden: float = -0.618            # the same for the hidden layers
    # structure
    tick: int = 20                             # steps between growth and wiring checks
    ready: float = 0.8                         # a set learns with its own neurons once it has this share of them
    draft: bool = True                         # unknown inputs: learn on a temporary copy of the network
    # pruning
    prune: bool = True
    prune_every: int = 100                     # steps between checks
    memory: int = 30                           # checks a neuron's best score is remembered for: one full cycle here
    grace: int = 5                             # checks a new neuron is left alone
    idle_below: float = 0.1                    # idle = best score under this share of its group's average
    max_share: float = 0.05                    # at most this share of a layer goes in one check
    floor: int = 4                             # a group never gets smaller than this
    ghost_fade: float = 3000.0                 # steps, 0 switches the trace off

    def but(self, **changes) -> "SenetConfig":
        return replace(self, **changes)


@dataclass(frozen=True)
class RigidConfig:
    """The rival: a network of fixed size with the same input selector and the same surprise rule."""
    hidden: tuple[int, int] = (34, 46)
    n_inputs: int = 196
    n_classes: int = 10
    lr: float = 0.5
    weight_decay: float = 1e-4
    gain: float = 0.7
    surprise_out: float = 1.5
    surprise_hidden: float = -0.3


PRESETS = {
    "small": SenetConfig(),
    "large": SenetConfig(start_hidden=(100, 90), grow_second=20),
    "rigid-34x46": RigidConfig(hidden=(34, 46)),       # same cost as small
    "rigid-28x67": RigidConfig(hidden=(28, 67)),
    "rigid-46x54": RigidConfig(hidden=(46, 54)),       # as many stored weights as small has at the end
    "rigid-58x64": RigidConfig(hidden=(58, 64)),       # as many as small has at its peak
    "rigid-80x100": RigidConfig(hidden=(80, 100)),     # same cost as large
    "rigid-100x70": RigidConfig(hidden=(100, 70)),
}
