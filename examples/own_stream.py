"""SENET-P on your own stream. Here: 60 sensors, four machine states, and two operating modes that take turns.

In each mode another group of 20 sensors says something about the state, 5 of them in both modes. The network is not
told which mode is on. Replace `batch` with your own source: rows of standardised numbers and one label per row.
"""
import numpy as np

from senet_p import RigidConfig, RigidNetwork, SenetConfig, SenetP

SENSORS, STATES, BATCH, VISIT = 60, 4, 16, 800
rng = np.random.default_rng(7)
useful = [np.arange(0, 20), np.arange(15, 35)]                       # the sensors that matter in each mode
pattern = [rng.normal(0, 0.8, (STATES, 20)) for _ in useful]         # what they read in each state


def batch(mode):
    y = rng.integers(0, STATES, BATCH)
    x = rng.normal(0, 1, (BATCH, SENSORS)).astype(np.float32)
    x[:, useful[mode]] += pattern[mode][y].astype(np.float32)
    return x, y


VISITS = 8
settings = SenetConfig(n_inputs=SENSORS, n_classes=STATES, start_hidden=(16, 16), grow_second=4,
                       memory=2 * VISIT // 100)                      # one full round of both modes, in checks of 100 steps
nets = {"SENET-P": SenetP(settings), "rigid": RigidNetwork(RigidConfig((16, 16), n_inputs=SENSORS, n_classes=STATES))}

print("visit  mode   " + "   ".join(f"{name:>8s}" for name in nets) + "   neurons   sets known")
for visit in range(VISITS):
    mode, hits = visit % 2, dict.fromkeys(nets, 0)
    for _ in range(VISIT):
        x, y = batch(mode)
        for name, net in nets.items():
            hits[name] += int((net.learn(x, y) == y).sum())          # predictions are made before learning
    net = nets["SENET-P"]
    print(f"{visit + 1:5d}  {'AB'[mode]:>4s}   " + "   ".join(f"{hits[n] / VISIT / BATCH:8.1%}" for n in nets)
          + f"   {net.neurons[0]} x {net.neurons[1]}   {len(net.selector.sets)}")
print("computation, SENET-P / rigid:", round(nets["SENET-P"].multiply_adds / nets["rigid"].multiply_adds, 2))
