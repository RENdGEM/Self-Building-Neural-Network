![SENET-P, how to build version 1: a Purkinje cell drawn by Ramón y Cajal with four branches marked in red](docs/figures/cover.jpg)

# SENET-P, version 1

A small neural network that **grows neurons when its useful inputs change** and **prunes the ones that stay idle**. Plain numpy, about 340 lines for the network itself.

SENET is short for Self-Evolving NETwork, P for pruning. It is not the Squeeze-and-Excitation network ([Hu and others, 2018](https://arxiv.org/abs/1709.01507)), which is also called SENet.

**[Read the illustrated build guide (PDF)](docs/guide/senet-p-build-guide.pdf)** · [Design](docs/DESIGN.md) · [Results](results/README.md) · [Research record](research/README.md)

## Where it leads and where it does not

The rival is a rigid network: fixed size, same input selector, same learning rule, tuned on both image sets, slightly more computation. Accuracy points, 12 paired seeds, 95% intervals.

| Small network minus rigid 34 × 46 | digits | clothing |
|---|---|---|
| Whole training, 36,000 steps | **+1.29** [1.13, 1.44] | **+1.15** [0.92, 1.39] |
| First 100 steps after an old input set returns | **+3.89** [3.53, 4.26] | **+2.80** [2.43, 3.16] |
| First 3,000 steps | −0.10 [−0.38, 0.17] | +0.27 [0.12, 0.42], for 10% more computation |
| A set of inputs it has never seen | **−3.58** [−4.45, −2.71] | **−2.35** [−2.98, −1.71] |
| Computation over the whole training | 0.94 × | 0.90 × |

Read this before you quote the lead:

- **One kind of data stream, which we built.** Earlier versions lost to a rigid network on all four public streams we tried ([record](research/public_data/RESULT.md)) and on picture features ([record](research/pictures/RESULT.md)). Version 1 has not been run there.
- **No early lead at equal cost**, and it is behind whenever inputs are new.
- **Pruning adds no accuracy.** It saves 30% of the computation and 36% of the weights. Without it, version 1 would cost 1.3 times as much as its rival ([record](research/parts/RESULT.md)).
- Resting neurons cost no computation but are stored. Against a rigid network with as many weights, the lead is 0.3 to 0.9 points.
- Rivals trained with Adam and rivals that store old examples were not tried. Nobody outside the project has repeated the tests.

<p><img src="docs/figures/lead.png" width="49%" alt="Lead by round of 3,000 steps, growing from about zero to +1.9 points on digits and +1.5 on clothing"> <img src="docs/figures/where.png" width="49%" alt="Lead over the whole training, in the first 3,000 steps, after a return, and on a never-seen set"></p>

## Newer than version 1

[`early_lead/`](early_lead/README.md) holds the code of the newest network. It leads a rigid network of the same total cost from the first 3,000 steps on, by 0.5 points on digits and 0.3 on clothing. For that it computes 1.6 times as much early, and it is still behind on inputs it has never seen. It is research code. Everything else on this page is about version 1.

## Quick start

Python 3.10 or newer. The only dependency is numpy.

```bash
git clone https://github.com/RENdGEM/Self-Building-Neural-Network
cd Self-Building-Neural-Network
python -m pip install -e ".[test]"
python -m pytest -q      # 20 tests, about 10 seconds
senet-p demo             # watch it grow and prune, no download
```

Race it against its rival on three seeds. This downloads MNIST (10 MB) once.

```bash
senet-p run small --seeds 1024-1026
senet-p run rigid-34x46 --seeds 1024-1026
senet-p compare small rigid-34x46
```

One run of 36,000 steps took about 18 seconds on one core of a cloud machine. It has not been timed on a laptop.

## How it works

![The network: a selector switches noise off, each input set has its own first-layer neurons, the second layer is shared](docs/figures/network.png)

1. **Select.** Switch off inputs that say nothing about the label, and recognise known sets of useful inputs. Nobody tells the network when something changes.
2. **Grow.** A new set gets 40 first-layer and 10 second-layer neurons of its own. Neurons of resting sets stay as they are.
3. **Draft.** Unknown inputs are learned on a temporary copy. The best neurons are then copied into the new set.
4. **Read the whole list.** Neurons are connected to useful inputs that show up later.
5. **Prune.** A neuron goes if its best score of a whole round is under a tenth of its group's average. A ghost trace in the layer norm softens the cut.
6. **Pace.** A surprising loss makes the output layer learn faster and the hidden layers slower.

What each part is worth, as version 1 minus version 1 without it:

<img src="docs/figures/parts.png" width="560" alt="Reading the whole list +1.97 on digits and −0.11 on clothing, ghost trace +0.26 and +0.12, draft +0.15 and +0.05, pruning −0.17 and −0.01">

## Use it on your own stream

```python
from senet_p import SenetConfig, SenetP

net = SenetP(SenetConfig(n_inputs=60, n_classes=4, start_hidden=(16, 16), grow_second=4, memory=16))
for x, y in stream:              # x: standardised rows, y: labels from 0
    guess = net.learn(x, y)      # predicts first, then learns
print(net.neurons, net.weights_stored, net.events[-3:])
```

`memory` must cover one full round of your situations, in checks of 100 steps. [`examples/own_stream.py`](examples/own_stream.py) is a complete example. There the labels keep their meaning, and the network is level with a rigid one, for 0.59 of the computation.

It may suit data whose useful inputs change and come back. If the same inputs matter all the time, take an ordinary network.

## Reproduce

```bash
make reproduce           # 192 runs, about 15 minutes on 4 cores
make table               # the full results table
```

Version 1 was rewritten from a research script. All 192 runs give the same numbers as the originals, step by step: hits, computation, size and every pruned neuron. Another processor or numpy version may differ in the last digits, and after many steps that can move single runs a little.

## Layout

```
src/senet_p/   network.py, selector.py, surprise.py, layers.py, the rival in rigid.py, the test world in stream.py
tests/         20 tests on made-up patterns
examples/      your own stream
results/       numbers of every run
research/      rules written before the runs, raw notes, failed tests
early_lead/    the newest network, research code, with its own rules and results
docs/          design notes and the build guide

autoConfiguratingAnn.cpp   the earlier C++ network of 2025, see below
```

## The earlier network in this repository

[`autoConfiguratingAnn.cpp`](autoConfiguratingAnn.cpp), from April 2025, is a small C++ network that chooses its own layer sizes. It chooses them once, before training, from the amount of data and the accuracy you ask for. SENET-P changes its size while it trains. The two share no code, and the C++ file is unchanged.

## Known flaws

- For about 14 steps after a change, neurons of the set just left are trained on the wrong inputs.
- The prune limit is relative to the group's average. On one public stream it cut a layer from 100 neurons to 4. The floor of 4 does not prevent that, so watch the neuron count.
- At most 8 input sets are stored, and the selector needs labels.

## Earlier work this stands on

Growing during training: [Dynamically Expandable Networks](https://arxiv.org/abs/1708.01547), [Self-Expanding Neural Networks](https://arxiv.org/abs/2307.04526). Own neurons per situation: [context-dependent gating](https://arxiv.org/abs/1802.01569). The usefulness score: [Molchanov and others, 2019](https://arxiv.org/abs/1906.10771). Reviving or replacing idle units: [ReDo](https://arxiv.org/abs/2302.12902). Stable and free units in one network: [NISPA](https://arxiv.org/abs/2206.09117). Learning rates that react to change: [arXiv 2303.15634](https://arxiv.org/abs/2303.15634). The main ingredients are therefore not new. We have not found this combination elsewhere, which does not prove that nobody has tried it.

## How this was made

The owner of the repository set the questions and chose the direction, among them the ideas of removing idle neurons and keeping a stable core. Claude, an AI model made by Anthropic, wrote the code, ran the tests and wrote most of the text. Results were counted twice with separate scripts, which is not the same as an outside check.

SENET-P: [MIT](LICENSE). The C++ file of 2025 is not covered by that licence. The engravings in the guide come from books that are out of copyright, scanned by the Internet Archive. Sources are listed [here](docs/guide/IMAGES.md).
