# Change log

## Unreleased

- `early_lead/`: research code, rules and results of the newest network. Version 1 is unchanged.

## 1.0.0, 25 December 2026

First release. This is the network of the project's Step 13, "small" and "large", rewritten from a 551-line research script with about 70 options into a package that holds only what version 1 uses.

- Growth: 40 first-layer and 10 second-layer neurons for each new input set (100 and 20 in the large one).
- Pruning: idle neurons are removed every 100 steps, for as long as the network runs.
- Repairs found on the way: the draft, the ghost trace, neurons that read their set's whole list of inputs.
- The surprise rule sets the step sizes.
- A rigid rival with the same selector and the same learning rule.
- All 192 runs behind the results table give exactly the same numbers as the research script on the machine they were checked on.
- One repair to the research script: when an input set turns out to be a false start and is dropped, the count of its pruned neurons is dropped with it. This changes nothing in the 192 runs.

### Known flaws

- For about 14 steps after a change, the neurons of the set just left are trained on the wrong inputs.
- The prune threshold is relative to the group's average. On one public stream it cut a layer from 100 neurons to 4. The floor of 4 neurons per group does not prevent that.
- At most 8 input sets are stored.
