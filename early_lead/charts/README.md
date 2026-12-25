# SENET's early lead: results of 25 December 2026

SENET (Self-Evolving NETwork; not the Squeeze-and-Excitation network "SENet") is compared with rigid networks that never change their size or wiring. This is the newest network. It is **not** version 1 of this repository. The code and how to run it are in [the folder above](../README.md).

456 runs on new random seeds, on handwritten digits (MNIST) and photos of clothing (Fashion-MNIST). Both sides use the same learning rule, the same extra training on new inputs and the same store of output layers. The pass rules were written before the runs, and the results were counted twice with separate scripts.

**In short:** at the same total computation SENET leads from the first 3,000 steps on. It has about three quarters of its final lead by steps 3,000 to 6,000. At step 3,000 it already remembers earlier inputs better than a rigid network that has computed as much.

## Limits, read them with the result

- In the first 3,000 steps SENET computes 1.6 times as much as the rigid network of the same total computation. Against a rigid network that also computes that much early, it is level until old inputs return.
- On inputs it has never seen it is 1.56 (digits) and 0.92 (clothing) points behind. That rule failed.
- It stores about 44,000 to 45,000 weights at its peak. The rigid networks store 10,100, 11,500 and 17,500, and no rigid network with as many weights as SENET was tested.
- It ran on one kind of data stream, built for this project, at one network size. Older versions lost on every public stream tried, and this version has not run on one. Nobody outside the project has repeated the test.
- The extra training and the stored output layers help both sides. They are no evidence for growing or removing neurons.

## Charts and diagram

![SENET's lead over the rigid network of the same total computation, per 3,000 steps](1_lead_over_training.png)

**Why old inputs are remembered**

![Diagram: SENET keeps a group of neurons for each set of inputs, the rigid network trains the same neurons every time](2_why_it_remembers_diagram.png)

**Memory at step 3,000, with the hidden layers frozen**

![Accuracy with frozen hidden layers, SENET against a rigid network with the same computation so far](3_memory_at_step_3000.png)

**At equal early computation the lead starts when old inputs return**

![Lead per visit to a set of inputs, for inputs that change every 1,000 and every 500 steps](4_lead_starts_when_inputs_return.png)

**What it costs**

![Computation relative to the rigid network, and stored weights](5_computation_and_stored_weights.png)

## Every comparison

SENET minus the rigid network, in accuracy points, with 95% intervals. Early rows have 24 seeds, whole-training and never-seen rows 12.

| Rival | Measured | Digits | Clothing | Rule |
|---|---|---|---|---|
| 42 by 36, same total computation | First 3,000 steps | +0.52 [0.29, 0.74] | +0.27 [0.13, 0.41] | Passed |
| 42 by 36 | Steps 3,000 to 6,000 | +1.42 [1.24, 1.60] | +1.04 [0.85, 1.23] | Passed |
| 42 by 36 | Whole training, 36,000 steps | +1.75 [1.62, 1.88] | +1.34 [1.16, 1.51] | Passed |
| 50 by 28, best over long training | Whole training | +1.27 [1.08, 1.46] | +1.01 [0.85, 1.17] | Passed |
| 74 by 36, same early computation | First 3,000 steps | +0.03 [-0.16, 0.22] | +0.10 [-0.05, 0.24] | Level, as forecast |
| 74 by 36 | Steps 3,000 to 6,000 | +0.72 [0.59, 0.86] | +0.81 [0.64, 0.98] | Passed |
| 74 by 36 | First 3,000 steps, inputs change every 500 | +0.62 [0.38, 0.86] | +0.55 [0.41, 0.69] | Passed |
| 74 by 36 | Whole training | +1.00 [0.84, 1.16] | +0.97 [0.84, 1.10] | No rule |
| 74 by 36 | Memory: frozen layers at step 3,000, sets left earlier | +6.02 [5.42, 6.63] | +4.41 [3.79, 5.03] | Passed |
| 74 by 36 | Memory: first 100 steps after a return | +3.46 [2.95, 3.96] | +2.81 [2.31, 3.31] | Passed |
| 42 by 36 | Inputs never seen, after 36,000 steps | -1.56 [-1.86, -1.25] | -0.92 [-1.55, -0.29] | **Failed** |

SENET's computation over the whole training: 0.98 (digits) and 0.83 (clothing) times the 42 by 36 network, 0.93 and 0.77 times the 50 by 28 network, 0.61 and 0.51 times the 74 by 36 network.
