# The newest network: the lead comes early

This is the updated SENET of 25 December 2026. It is **research code, not version 1**: one script with many options from older tests, not covered by the package's 20 tests. Version 1 in [`src/senet_p`](../src/senet_p) is unchanged.

In our test it led a rigid network of the same total cost from the first 3,000 steps on, by 0.5 points on digits and 0.3 on clothing.

## Read this before you quote it

- In the first 3,000 steps it computes **1.6 times** as much as the 42 × 36 network, and saves that later. Against a network that spends as much early, its lead starts when the first old input set comes back.
- It is still **behind on inputs it has never seen**, by 1.6 points on digits and 0.9 on clothing.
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
