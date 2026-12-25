---
name: Step 13, neurons that read every useful input, at equal cost, two sizes, two image sets
description: Rules and forecasts written before the runs, 25 December 2026, 02:33 UTC
---
# Question
Does our network lead a rigid network of equal cost on BOTH image sets, now that its neurons read every useful input? Step 11 passed on clothing and failed on digits.

# What changed (practice, 244 runs, used seeds 110-113, 18,000 steps)
The list of useful inputs of a set grows while it is in use, but its neurons got no new connections. On digits they read 36 of 78 useful inputs, on clothing 62 of 80. Repair, "fill": a set's own neurons read every input on its list; new connections start at zero. To stay at equal cost the second layer is smaller. The rigid rivals were tuned again over shape, factor and step on both image sets.

# Networks (36,000 steps, seeds 1024 to 1035, digits and clothing, 168 runs)
| Name | What | Cost against its rival |
|---|---|---|
| small | ours, 40x44 at the start, 10 more second-layer neurons per set, fill | about 0.9 |
| small_nofill | the same without fill | lower |
| r34x46, r28x67 | rigid, surprise rule, factor 0.7 | 1 |
| large | ours, 100x90 at the start, 20 more per set, fill | about 1 |
| r80x100, r100x70 | rigid, surprise rule, factor 0.7 | 1 |
Everything else as in Step 11. Code: grow7.py.

# Rules (95% paired intervals over 12 seeds). Each must hold on BOTH image sets
1. Small, equal cost: whole training above 0 against both rigid networks, mean cost no higher than r34x46.
2. Large, equal cost: the same against r80x100 and r100x70, mean cost at most 1.02 of r80x100.
3. The cause: fill minus no fill above +0.5 on digits, and not below -0.3 on clothing.
4. First 3,000 steps: small above 0 against r34x46.
5. After returns: above +1 against the rigid networks, at both sizes.
6. Never-seen set: less than 1 point behind, at both sizes.
If rule 1 or 2 fails on an image set, the lead is not claimed for that set and size.

# Forecasts (points, ours minus the better rigid network of the pair)
| | digits | clothing |
|---|---|---|
| Small, whole | +1.1 [0.5, 1.7] | +1.0 [0.6, 1.4] |
| Large, whole | +0.5 [-0.1, 1.0] | +0.6 [0.2, 1.0] |
| Fill minus no fill, small | +1.7 [1.0, 2.4] | 0.0 [-0.3, 0.3] |
| Small, first 3,000 | +0.1 [-0.5, 0.6] | -0.1 [-0.5, 0.3] |
| Small, after returns | +3.2 [2.3, 4.0] | +2.6 [2.0, 3.2] |
| Never seen, small | -3.4 [-4.5, -2.2] | -0.6 [-1.4, 0.3] |
Chance to pass: rule 1 80%, rule 2 55%, rule 3 80%, rule 4 10%, rule 5 75%, rule 6 3%.
