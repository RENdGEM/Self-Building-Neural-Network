# Results of version 1

SENET-P minus a rigid network of fixed size, on the same images. Accuracy points, 12 paired seeds (1024 to 1035), 95% intervals. Computation is SENET-P's share of the rival's multiply-adds over the whole training.

- **Whole training:** all 36,000 steps, each batch scored before the network learns from it.
- **After a return:** the first 100 steps of each visit in the last 12,000 steps.
- **Never-seen inputs:** 1,000 steps of a fourth situation after the main stream.

### Digits

| SENET-P minus | whole training | first 3,000 steps | after a return | never-seen inputs | computation | seeds ahead |
|---|---|---|---|---|---|---|
| small, rigid-34x46 (equal cost) | +1.29 [+1.13, +1.44] | −0.10 [−0.38, +0.17] | +3.89 [+3.53, +4.26] | −3.58 [−4.45, −2.71] | 0.94 | 12 of 12 |
| small, rigid-28x67 (equal cost) | +1.88 [+1.74, +2.03] | +0.01 [−0.21, +0.24] | +4.64 [+4.30, +4.98] | −3.26 [−4.16, −2.37] | 0.93 | 12 of 12 |
| small, rigid-46x54 (as many weights as at the end) | +0.69 [+0.54, +0.84] | −0.51 [−0.72, −0.30] | +3.28 [+2.96, +3.59] | −4.22 [−5.06, −3.39] | 0.68 | 12 of 12 |
| small, rigid-58x64 (as many weights as at the peak) | +0.30 [+0.18, +0.43] | −0.81 [−1.02, −0.59] | +2.77 [+2.45, +3.08] | −4.67 [−5.51, −3.84] | 0.52 | 12 of 12 |
| large, rigid-80x100 (equal cost) | +1.09 [+0.97, +1.21] | −0.03 [−0.14, +0.08] | +3.09 [+2.76, +3.42] | −2.66 [−3.26, −2.05] | 0.92 | 12 of 12 |
| large, rigid-100x70 (equal cost) | +0.74 [+0.58, +0.90] | −0.20 [−0.39, −0.02] | +2.75 [+2.47, +3.04] | −2.79 [−3.51, −2.07] | 0.91 | 12 of 12 |

### Clothing

| SENET-P minus | whole training | first 3,000 steps | after a return | never-seen inputs | computation | seeds ahead |
|---|---|---|---|---|---|---|
| small, rigid-34x46 (equal cost) | +1.15 [+0.92, +1.39] | +0.27 [+0.12, +0.42] | +2.80 [+2.43, +3.16] | −2.35 [−2.98, −1.71] | 0.90 | 12 of 12 |
| small, rigid-28x67 (equal cost) | +1.30 [+1.09, +1.52] | +0.26 [+0.07, +0.45] | +2.94 [+2.53, +3.34] | −2.12 [−2.74, −1.51] | 0.89 | 12 of 12 |
| small, rigid-46x54 (as many weights as at the end) | +0.86 [+0.62, +1.10] | −0.01 [−0.23, +0.22] | +2.43 [+2.08, +2.78] | −2.61 [−3.33, −1.89] | 0.66 | 12 of 12 |
| small, rigid-58x64 (as many weights as at the peak) | +0.72 [+0.50, +0.94] | −0.12 [−0.31, +0.07] | +2.09 [+1.73, +2.45] | −2.77 [−3.42, −2.13] | 0.50 | 11 of 12 |
| large, rigid-80x100 (equal cost) | +1.01 [+0.82, +1.19] | +0.39 [+0.26, +0.52] | +2.24 [+1.98, +2.49] | −0.90 [−1.37, −0.43] | 0.87 | 12 of 12 |
| large, rigid-100x70 (equal cost) | +0.86 [+0.65, +1.07] | +0.07 [−0.07, +0.21] | +2.12 [+1.84, +2.40] | −0.86 [−1.38, −0.34] | 0.85 | 12 of 12 |

## How to read it

- The rules for this test were written before the runs ([step13](../research/step13/PREREG.md)). Two of them failed: no early lead on digits, and more than 1 point behind on never-seen inputs.
- "Equal cost" holds for the whole training. In the first 3,000 steps SENET-P spends 7 to 15% more than its rival.
- The two comparisons with equal weights were added afterwards on the same seeds, and those rigid shapes were not tuned.
- The lead was repeated on 12 fresh seeds (1100 to 1111): +1.34 [1.12, 1.56] on digits and +1.02 [0.82, 1.23] on clothing against rigid 34 × 46 ([parts](../research/parts/RESULT.md)).

## Same numbers as the research script

Version 1 is a rewrite. For all 192 runs (two image sets, eight networks, 12 seeds) the package gives exactly the stored results of the original script: correct answers per 100 steps, multiply-adds, network size, every pruned neuron, and accuracy on the never-seen set. Checked on 25 December 2026 with Python 3.13.18 and numpy 2.5.3 on Linux x86-64.

[`per_seed.csv`](per_seed.csv) holds the numbers of every run. `make reproduce && make table` builds the table again.
