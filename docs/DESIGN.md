# How SENET-P version 1 works

The code is the specification: [`network.py`](../src/senet_p/network.py) is about 340 lines and follows the order of this page. For a slower walk with pictures, read the [build guide](guide/index.html).

## The network

196 inputs, two hidden layers with layer norm and ReLU, 10 outputs. The small preset starts with 40 and 44 hidden neurons. After the second layer comes a constant factor of 0.7. Training is plain gradient descent on batches of 16, step size 0.5, weight decay 0.0001. Accuracy is always measured on a batch before the network learns from it.

Every first-layer neuron belongs to one input set and reads only the inputs on that set's list. The second layer and the output layer are shared.

## Six rules

**1. Select the inputs.** For each input, compare how much its average differs between the classes with how much it varies within a class (an F value, about 1 for noise). Running averages over about 20 batches decide which inputs are on (F above 4). A choice that stays steady becomes a stored set. Averages over about 5 batches decide which stored set is in use now: a set is recognised as a whole when its strong inputs reach 85% of the F value they usually have. The selector sees inputs and labels and is never told that something changed.

**2. Give every new set its own neurons.** When a set is recognised for the first time, it gets 40 first-layer and 10 second-layer neurons. The first set takes the 40 the network starts with. Resting neurons keep their weights.

**3. Learn unknown inputs on a draft.** Until the set is known, all first-layer neurons may learn, and may read everything, on a temporary copy. Once it is known, the 40 that learned most about the new inputs, by (weights on the new inputs)² × (outgoing weights)², are copied into the new neurons, and the old ones get their old weights back.

**4. Read the whole list.** A set's list gets longer while the set is in use. Every 20 steps its neurons are connected to every input on the list. New connections start at zero, and connections to inputs that left the list are cut.

**5. Prune the idle.** Each neuron has a usefulness score, the average of (output × gradient)² over about 100 steps. That is a first-order guess of how much the loss would move without it. Every 100 steps the score is written down, and a neuron is judged by its best entry in the last 30 checks, which is one full round of the three situations. It is removed if that best entry is under a tenth of the average best entry of its group. The group is its input set in layer 1 and the whole layer in layer 2. New neurons have 500 steps of grace, at most 5% of a layer goes at once, and no group falls under 4.

A removed second-layer neuron leaves a **ghost trace** in the layer norm: the count, the sum and the sum of squares of the removed values stay in the mean and the variance, and fade over 3,000 steps. Without it, all other neurons jump.

**6. Let surprise set the pace.** m = log(recent loss ÷ long-run loss) ÷ log(1.618). The recent loss covers about 2 steps, the long-run loss about 500. The output layer's step size is multiplied by 1.618^(1.5 m), the hidden layers' by 1.618^(−0.618 m), each between 0.24 and 4.24. The rigid rival uses the same rule with −0.3 for the hidden layers, which was its best setting. The number 1.618 is only a unit; tests found nothing special about it.

## The settings and where they came from

All of them sit in [`config.py`](../src/senet_p/config.py) and in the constants of [`selector.py`](../src/senet_p/selector.py). They were chosen in practice runs on seeds that no reported result uses. The rigid rivals were tuned over the same settings, shapes included, on both image sets.

| Setting | Small | Large | What it does |
|---|---|---|---|
| `start_hidden` | 40, 44 | 100, 90 | Neurons at the start, and first-layer neurons per set |
| `grow_second` | 10 | 20 | Second-layer neurons per new set |
| `memory` | 30 checks | same | Must cover one full round of your situations, or useful neurons are pruned while they rest |
| `idle_below` | 0.1 | same | Higher prunes more |
| `ghost_fade` | 3,000 steps | same | 0 switches the trace off |

## Counting the cost

Multiply-adds per step: 3 × batch × (first-layer connections in use + neurons at work × second layer + 10 × second layer), for the forward pass, the backward pass and the update, plus the selector and the usefulness scores. Resting neurons cost nothing to compute and are counted as stored weights. Bias terms, layer norm and copying are left out on both sides.
