---
name: Step 15 result, SENET's later lead now comes early, in learning and in memory
description: Fresh seeds 1200-1223, 456 runs, two image sets, two paces of the stream, 25 December 2026
---
# Result (counted twice by separate scripts, rules written first, seven of eight parts passed on both image sets)
**SENET leads the best rigid network of the same total cost from the first 3,000 steps on. By steps 3,000 to 6,000 it has about three quarters of the lead it reaches at the end. Its memory is ahead before any old input has come back: with hidden layers frozen at step 3,000 it knows the two earlier input sets 6.0 (digits) and 4.4 (clothing) points better than a rigid network that has computed as much by then.**

| SENET minus | digits | clothing |
|---|---|---|
| rigid 42x36 (same total cost), first 3,000 steps | +0.52 [0.29, 0.74] | +0.27 [0.13, 0.41] |
| same, steps 3,000 to 6,000 | +1.42 [1.24, 1.60] | +1.04 [0.85, 1.23] |
| same, whole training | +1.75 [1.62, 1.88] | +1.34 [1.16, 1.51] |
| share of the later lead (24,000 to 36,000) that is there by 3,000 to 6,000 | 73% (Step 14: 47%) | 77% (Step 14: 35%) |
| rigid 74x36 (same computation in the first 3,000 steps), first 3,000 | +0.03 [-0.16, 0.22] level | +0.10 [-0.05, 0.24] level |
| same, steps 3,000 to 6,000 | +0.72 [0.59, 0.86] | +0.81 [0.64, 0.98] |
| same, whole training, SENET at 0.61 and 0.51 of its computation | +1.00 [0.84, 1.16] | +0.97 [0.84, 1.10] |
| same, first 3,000 steps when input sets change every 500 steps instead of 1,000 | +0.62 [0.38, 0.86] | +0.55 [0.41, 0.69] |
| rigid 50x28, step .35 (best over long runs), whole training | +1.27 [1.08, 1.46] | +1.01 [0.85, 1.17] |
| MEMORY, frozen at step 3,000, sets left earlier, against 74x36 | +6.02 [5.42, 6.63] | +4.41 [3.79, 5.03] |
| MEMORY, first 100 steps after a return, steps 3,000 to 6,000, against 74x36 | +3.46 [2.95, 3.96] | +2.81 [2.31, 3.31] |
| never-seen set after 36,000 steps, against 42x36 | -1.56 [-1.86, -1.25] | -0.92 [-1.55, -0.29] |
Computation of SENET against 42x36: 1.66 and 1.63 times in the first 3,000 steps, 0.98 and 0.83 over the whole training.

| Rule | Digits | Clothing |
|---|---|---|
| 1. First 3,000 steps ahead at the same total cost | passed | passed |
| 2. Two thirds of the later lead by steps 3,000 to 6,000 | passed | passed |
| 3a. Same early cost, steps 3,000 to 6,000 | passed | passed |
| 3b. Same early cost, stays of 500 steps, first 3,000 | passed | passed |
| 4a. Frozen memory check, 3 points | passed | passed |
| 4b. After returns, same early cost | passed | passed |
| 5. Whole training, both rivals | passed | passed |
| 6. Never-seen set less than 1 behind | FAILED | FAILED (0.92 behind, but the interval goes to 1.55) |

# What to say with it
- In the first 3,000 steps of the usual stream no input set returns. There SENET is only level with a rigid network that computes as much. Its lead starts with the first return. When sets return after 1,500 steps, it leads within the first 3,000.
- The extra updates on recent examples and the stored output layers are on both sides. They help both and are no evidence for growing.
- SENET stores 44,000 to 45,000 weights at its peak, 42x36 stores 10,100, 74x36 17,500. No rival stored as many.
- One kind of stream, built here. The 500-step version is another pace of it, not other data. Earlier versions lost on four public streams and CORe50; this one was not run there.
- Claude chose the settings and wrote the rules. No outside person has repeated it.

# This weakens Step 14
A rigid 34x46 that trains twice per step in the first 1,500 steps gains 1.1 (digits) and 0.9 (clothing) points in the first 3,000 steps at 1.04 times the total cost (practice, 12 seeds). That is more than the early lead of Step 14 (+0.85 and +0.25). So the rigid rivals of Step 14 were not the strongest early. Quote Step 15 for the early lead, not Step 14.

# What was changed in SENET
1. Two extra updates per step while an input set is unknown or in its first 200 steps of use (both sides). 2. Step size .35. 3. The second layer never falls under 24 neurons: no run collapsed this time.

# Forecasts
21 of 22 ranges held. The miss: digits, first 3,000 steps against 42x36, +0.52 where 0.6 to 1.3 was expected.

# Next, not started
1. The never-seen gap. 2. A rigid rival with as many stored weights. 3. This version on a public stream whose useful inputs return.
