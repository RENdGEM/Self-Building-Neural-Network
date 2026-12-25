---
name: Step 13 result, at equal cost our network leads on both image sets and at two sizes
description: Its neurons were blind to half of the useful inputs on digits. Repaired, tested on seeds 1024-1035, 168 runs plus 96. 25 December 2026
---
# Result (counted twice by separate scripts, same numbers)
**At equal computation our network now leads the rigid one over the whole training on digits and on clothing, at a small and at a three times larger size, in 12 of 12 seeds in all eight comparisons.** Both sides use the surprise rule, and the rigid shapes, factor and step were tuned again on both image sets.

| Ours minus rigid, whole training | digits | clothing | cost of ours |
|---|---|---|---|
| Small, against 34x46 | +1.29 [1.13, 1.44] | +1.15 [0.92, 1.39] | 0.94 and 0.90 |
| Small, against 28x67 | +1.88 [1.74, 2.03] | +1.30 [1.09, 1.52] | 0.93 and 0.89 |
| Large, against 80x100 | +1.09 [0.97, 1.21] | +1.01 [0.82, 1.19] | 0.92 and 0.87 |
| Large, against 100x70 | +0.74 [0.58, 0.90] | +0.86 [0.65, 1.07] | 0.91 and 0.85 |

| Rule, written before the runs | Result (digits, clothing) | Verdict |
|---|---|---|
| 1. Small, equal cost, above 0 | see above | Passed on both |
| 2. Large, equal cost, above 0 | see above | Passed on both |
| 3. The cause: reading all inputs minus not | +1.97 [1.65, 2.29], -0.11 [-0.16, -0.06] | Passed on both |
| 4. First 3,000 steps above 0 against 34x46 | -0.10 [-0.38, 0.17], +0.27 [0.12, 0.42] | Failed on digits, passed on clothing |
| 5. After returns above +1, both sizes | +2.8 to +4.6, +2.1 to +2.9 | Passed on both |
| 6. Never-seen set, less than 1 behind, both sizes | -2.7 to -3.6, -0.9 to -2.4 | Failed on both |

**Correction, added 25 December, 08:33 UTC.** Equal cost was counted over the whole training. In the first 3,000 steps our network spends 7 to 15 percent MORE than the rigid one (small against 34x46: 1.09 on digits, 1.10 on clothing), because idle neurons are only removed later. So the early +0.27 on clothing is not a lead at equal cost.

# The cause
The list of useful inputs of a set grows while it is in use. Our neurons got no connections to the inputs that joined later, so on digits they read 35 of 78 and on clothing 63 of 80. A rigid network reads all of them. This was a fault in our own rule, not a limit of growing. Faster learning of settled neurons (practice -0.3) and keeping more neurons (-0.3) did nothing. So the two causes named after Step 11, too slow or too few, were both wrong.
Within a stay the lead still falls, from +3.8 to +0.6 on digits and from +2.7 to +0.7 on clothing, but it no longer turns negative.

# The strongest objection, checked afterwards on the same seeds (exploratory, 96 runs)
Ours computes no more, but it stores more weights, because the neurons of the other sets rest. Rigid networks with as many weights, which then compute 1.5 to 2.4 times as much:
| Whole training | digits | clothing |
|---|---|---|
| Small, against 46x54 (weights of ours at the end) | +0.69 [0.54, 0.84] | +0.86 [0.62, 1.10] |
| Small, against 58x64 (weights at the peak) | +0.30 [0.18, 0.43] | +0.72 [0.50, 0.94] |
| Large, against 128x96 (at the end) | +0.61 [0.45, 0.76] | +0.79 [0.59, 0.99] |
| Large, against 160x120 (at the peak) | +0.48 [0.35, 0.60] | +0.72 [0.53, 0.90] |
The lead stays, smaller. In the first 3,000 steps on digits these larger rigid networks are 0.3 to 0.8 ahead. They were not tuned at these shapes.

# Limits
- One kind of stream, built here: three overlapping input sets that return, labels reshuffled every 100 steps. Versions up to Step 11 lost on all four public streams tried, and this version was not run there.
- On inputs never seen ours is still 0.9 to 3.6 behind at equal cost.
- Rigid rivals trained with Adam or with stored examples were not tried.
- Tiny networks. The practice used four seeds and 244 runs.

# Forecasts
Main test: 11 of 12 ranges held. Missed: the never-seen set on clothing, -2.4, said -0.6 [-1.4, 0.3]. Equal weights: 8 of 8 held. In practice the forecast for a rigid 40x30 missed.

# Files
PREREG.md, PREREG_weights.md, written_before.txt, grow7.py (grow5.py of Step 11 with a read-out and an unused speed option; fill=1 was already in the code), jobs.py, go.sh, test_jobs.txt, mem_jobs.txt, analyze_step13.py, recount_step13.py, analyze_weights.py, results_*.txt, recount_step13.txt, raw_runs_*.tar.gz, practice/. The run was cut after 42 of 168 runs by a usage limit and continued later with the same files; nothing was read in between.
