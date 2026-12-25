---
name: Result, Rialto
description: Fourth public stream, rules written before the download. 25 December 2026
---
# On Rialto the S.E.N. loses too, and so does the simpler memory
82,250 examples, 27 colour values, 10 buildings, 20 days. Rules in PREREG_RIALTO.md. 10 seeds, paired 95% intervals, both orders (the labels of the file run 0 to 9 in a strict cycle, so every test was repeated with each group of ten shuffled).

| | File order | Groups of ten shuffled | Rule |
|---|---|---|---|
| Best rigid (128x128, chosen on the first tenth) | 68.82 | 70.31 | |
| S.E.N. minus best rigid | -0.43 [-0.80, -0.06] | -3.73 [-4.00, -3.46] | 4: fails |
| the same at equal computation | -0.38 [-0.75, -0.02] | -1.90 [-2.14, -1.66] | 4: fails |
| Recall by alarm minus best rigid | -2.68 [-3.22, -2.13] | -2.65 [-3.26, -2.04] | 2: fails |
| the same at equal computation | -1.01 [-1.37, -0.65] | -0.69 [-1.21, -0.16] | 3: fails |
| Room: gain of a perfect filing system (3 seeds) | +0.54 (0.31 to 0.73) | +0.29 (0.21 to 0.35) | 1: not in both orders |
| the same on shuffled data | -0.23 | -0.23 | control |

- Rialto is the only one of four public streams where stored copies are worth anything. The gain is small, and our alarm does not find it: 37 alarms, and in only 1 to 2 of them was an old copy better.
- Best setting in hindsight (1 seed): rigid 67.81 and 69.33, S.E.N. 66.58 and 68.05. Tuning is not the reason.
- Bigger rigid networks are better here (8x16: 58.65, 256x128: 69.13), unlike on INSECTS.
- The S.E.N. in the second order was tuned to silent groups (gate 1), in the first to all neurons active (gate 0). That choice, made on two of twenty days, explains most of the gap between -0.4 and -3.7.
- Step 11's S.E.N. and the surprise rule: see results_rialto.txt. Both lose clearly to a plain rigid network.

Forecasts, counted per order: 4 of 8 held. 1: +0.8 [0.0, 2.5], held twice, but my 55% bet on "there is room" is lost. 2: +0.3 [-1.0, 2.0], missed twice. 3: +0.5 [-0.8, 2.2], held once of twice. 4: -0.4 [-1.5, 0.5], held once of twice.
