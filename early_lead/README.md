# The newest network: the lead comes early

This is the updated SENET of 25 December 2026. It is **research code, not version 1**: one script with many options from older tests, not covered by the package's 20 tests. Version 1 in [`src/senet_p`](../src/senet_p) is unchanged.

Accuracy points, SENET minus a rigid network with the same input selector, the same learning rule and the same extra updates. 456 runs, seeds 1200 to 1223, 95% intervals, rules written before the runs.

| Rival and stretch | digits | clothing |
|---|---|---|
| Same total cost (42 × 36), first 3,000 steps | **+0.52** [0.29, 0.74] | **+0.27** [0.13, 0.41] |
| Same total cost, steps 3,000 to 6,000 | **+1.42** [1.24, 1.60] | **+1.04** [0.85, 1.23] |
| Same total cost, all 36,000 steps | **+1.75** [1.62, 1.88] | **+1.34** [1.16, 1.51] |
| Same early cost (74 × 36), first 3,000 steps | +0.03 [−0.16, 0.22], level | +0.10 [−0.05, 0.24], level |
| Same early cost, all 36,000 steps | **+1.00** [0.84, 1.16] | **+0.97** [0.84, 1.10] |
| Memory of the sets left earlier, hidden layers frozen at step 3,000, against 74 × 36 | **+6.0** [5.4, 6.6] | **+4.4** [3.8, 5.0] |
| A set of inputs it has never seen, against 42 × 36 | **−1.56** [−1.86, −1.25] | **−0.92** [−1.55, −0.29] |

![SENET's lead over the rigid network of the same total computation, for every 3,000 steps](charts/1_lead_over_training.png)

![Diagram: SENET keeps a group of neurons for each set of inputs, the rigid network trains the same neurons every time](charts/2_why_it_remembers_diagram.png)

More charts, and a table of every comparison, are in [`charts/`](charts/README.md).

## Read this before you quote it

- In the first 3,000 steps it computes **1.6 times** as much as the 42 × 36 network, and saves that later. Against a network that spends as much early, its lead starts when the first old input set comes back.
- It is still **behind on inputs it has never seen**. That rule failed.
- It stores about 44,000 weights at its peak, the rivals 10,100 and 17,500. No rival with as many was run.
- One kind of stream, which we built. It was not run on public data, where earlier versions lost.
- Nobody outside the project has repeated it.

## What changed since version 1

1. Start wide, with 80 and 72 neurons, and prune from step 200 on.
2. A new neuron keeps all the weights it was born with, also those on inputs that are not on its list yet.
3. On unknown inputs, only the neurons of the set just left learn.
4. Two extra updates per step on examples of the last 100 steps, while a set is new. The rigid rival has this too.
5. The second layer never falls below 24 neurons.
6. Output layers are stored for each label rule and brought back. The rigid rival has this too.
7. Step size 0.35 instead of 0.5.

## Run it

From the top of the repository, after `python -m pip install -e .`:

```bash
bash early_lead/run.sh T/shortd digits early_lead/jobs/short.txt     # 6,000 steps, 12 seeds
```

The whole test is four lists on two image sets. `digits` goes to folders that end in `d`, `clothing` to folders that end in `f`.

```bash
for list in long short b frozen; do
  bash early_lead/run.sh T/${list}d digits   early_lead/jobs/$list.txt
  bash early_lead/run.sh T/${list}f clothing early_lead/jobs/$list.txt
done
python3 early_lead/analyze_step15.py T
python3 early_lead/recount_step15.py T      # a second count, written separately
```

A job line holds a name and `arm:sizes:step size:seed:options`. `senet` is our network. `r42`, `r50l` and `r74` are the rigid rivals.

## Files

[`PREREG.md`](PREREG.md) has the rules and forecasts, [`RESULT.md`](RESULT.md) the full result with the failed rule, `results_step15.txt` and `recount_step15.txt` the two counts. The wording of the first two was edited for this repository, the rules and numbers were not. "Step" numbers refer to the project's own series of tests, version 1 is Step 13.
