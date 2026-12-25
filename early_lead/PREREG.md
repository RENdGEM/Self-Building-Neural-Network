---
name: Step 15, does the later lead of SENET come early, in learning and in memory?
description: Rules and forecasts written before the test on fresh seeds 1200-1223
---
# Written 25 December 2026, before any run on these seeds (25 December 2026, 13:16 UTC)
**Why.** The lead that SENET reaches in later steps should come early, in learning and in memory. How cost counts was left open, so every rule names the computation, early and in total.

**Found first in the Step 14 runs.** The memory lead is at full size at the first return (+4 digits, +2.5 clothing). The lead in the calm part of a stay is what comes late. In the first 3,000 steps of the usual stream no input set returns at all.

**New since Step 14** (grow16.py, chosen on used seeds 110-121):
1. Two extra updates per step on examples of the last 100 steps, only while an input set is unknown or in its first 200 steps of use (xup=2, xg=200). The store is emptied when the labels or inputs change. BOTH sides have it. It helps the rigid network almost as much. A consequence for Step 14: its rigid rivals were not the strongest ones for the early stretch.
2. SENET only: step .35, and the second layer never falls under 24 neurons (floor2=24). In Step 14 the clothing runs with 15 or fewer had almost no lead.
3. Rigid rivals tuned again, three rounds, 15 settings: r42 = 42x36, step .5 (best early at the total cost of SENET), r50l = 50x28, step .35 (best over long runs at 6% more), r74 = 74x36, step .5 (best at the computation of SENET in the first 3,000 steps, so 1.6 times r42 all the time).

**Setting.** Stream A: as in Step 14, stays of 1,000 steps, first return at step 3,000. Stream B: stays of 500 steps, first return at step 1,500, no setting changed. Image sets digits and clothing.
A long: 36,000 steps, seeds 1200-1211. A short: 6,000 steps, seeds 1212-1223, r42 and r74 only. B: 6,000 steps, seeds 1200-1223. Memory check: stop at step 3,000 of stream A, freeze both hidden layers, train only the output layer for 300 steps with new labels on each input set, twice, seeds 1200-1223. It measures what the hidden layers still know of the two sets that were left 1,000 and 2,000 steps ago.

**Rules** (95 percent interval, each on digits and on clothing)
1. LEARNING EARLY, equal total cost: stream A, first 3,000 steps, SENET minus r42 above 0, with total computation over 36,000 steps at most that of r42.
2. THE LATER LEAD EARLY: stream A, 12 long runs, against r42. The lead in steps 3,000 to 6,000 is above 0 and at least two thirds of the lead in steps 24,000 to 36,000. In Step 14 it was 47% and 35%.
3. EQUAL EARLY COST, against r74: (a) stream A, steps 3,000 to 6,000, above 0. (b) stream B, first 3,000 steps, above 0. Stream A, first 3,000 steps, is reported too, forecast level.
4. MEMORY RETENTION EARLY, against r74: (a) frozen check at step 3,000, the two sets left earlier, at least 3 points ahead with the interval above 0. (b) the first 100 steps after each return in steps 3,000 to 6,000 of stream A, above 0.
5. WHOLE TRAINING: SENET minus r42 and minus r50l above 0 at no more total computation.
6. NEVER-SEEN SET after 36,000 steps: less than 1 behind r42.
If 1 fails on an image set, "learns early before a rigid network of equal total cost" is not said for that image set's first 3,000 steps. If 3b fails, the early lead of stream B is put down to computation. If 2 fails, the later lead is still late.

**Forecasts**
| SENET minus | digits | clothing |
|---|---|---|
| r42, A, first 3,000 | +0.9 [0.6, 1.3] | +0.1 [-0.1, 0.4] |
| r42, A, 3,000 to 6,000 | +1.6 [1.2, 2.0] | +1.1 [0.7, 1.5] |
| share of the later lead | 0.75 [0.6, 0.9] | 0.85 [0.65, 1.1] |
| r74, A, first 3,000 | +0.1 [-0.2, 0.4] | +0.05 [-0.2, 0.3] |
| r74, A, 3,000 to 6,000 | +0.7 [0.3, 1.1] | +0.8 [0.5, 1.2] |
| r74, B, first 3,000 | +0.8 [0.4, 1.2] | +0.5 [0.25, 0.8] |
| r74, frozen check, sets left earlier | +6 [4.5, 7.5] | +5 [4, 6.5] |
| r42, whole training | +1.9 [1.5, 2.3] | +1.1 [0.8, 1.4] |
| r50l, whole training | +1.5 [1.0, 2.0] | +0.9 [0.5, 1.3] |
| r42, never-seen set | -1.7 [-2.6, -0.8] | -0.9 [-1.7, 0] |
| total cost against r42 | 0.98 [0.92, 1.04] | 0.78 [0.70, 0.86] |
Chances given beforehand: rule 1 digits 95% (its cost part 70%), clothing 35%. Rule 2 85%, 90%. Rule 3a 97%, 97%; 3b 97%, 95%. Rule 4 98%. Rule 5 97%. Rule 6 fails on digits 90%, on clothing 40%.

**Said beforehand.** SENET stores about 41,000 to 44,000 weights at its peak, r42 10,100, r74 17,500. The stored output layers and the extra updates are on both sides and are no evidence for growing. One kind of stream, built here. Stream B is a second pace of the same stream, not a new kind of data.
