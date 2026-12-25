---
name: What each part of SENET-P version 1 is worth, result
description: In version 1 pruning saves 30% of the computation and adds no accuracy; the lead repeats on fresh seeds. 144 runs, 25 December 2026
---
# Result (two separate counts agree)
One part taken out at a time, 12 fresh seeds (1100-1111), 36,000 steps, points over the whole training with 95% paired intervals.

| Version 1 minus the version without | digits | clothing | computation of v1 |
|---|---|---|---|
| pruning | -0.17 [-0.23, -0.11] | -0.01 [-0.10, 0.07] | 0.70 and 0.69 |
| draft | +0.15 [0.05, 0.24] | +0.05 [-0.01, 0.11] | 1.00 |
| ghost trace | +0.26 [0.14, 0.37] | +0.12 [0.05, 0.19] | 1.02 and 1.03 |
| surprise rule | +13.2 [12.6, 13.7] | +8.7 [8.2, 9.2] | 0.95 and 1.05 |
| **the rigid 34x46, whole network against whole network** | **+1.34 [1.12, 1.56]** | **+1.02 [0.82, 1.23]** | 0.91 and 0.90 |

# Verdicts on the rules in PREREG.md
1. Adds accuracy on both image sets: the ghost trace and the surprise rule. Not pruning, and not the draft (digits only).
2. **Pruning in version 1 saves size and computation, not accuracy.** 30% less computation, 36% fewer weights at the end (11,361 against 17,667 on digits), for 0.2 points less on digits and no difference on clothing. In the last 12,000 steps it costs 0.5 and 0.1. Earlier versions gained 0.6 to 0.8 from it (Steps 7 and 9); that gain is gone since both sides use the surprise rule and neurons read their whole list.
3. The lead over the rigid rival repeats on fresh seeds, 12 of 12 on both.

# What it means
Without pruning version 1 would cost 1.30 times the rigid rival instead of 0.91. So the claim "ahead at equal cost" needs the pruning; the claim "more accurate" does not.

# Limits
Settings were tuned with all parts in place, and not again for the versions with a part missing. That can overstate a part, most of all the surprise rule: without it the best step size would be another one. A smaller network without pruning at equal cost was not run.

# Forecasts
Held: pruning (both), draft over the whole training (both), trace (both), lead (both). Missed: the surprise rule (said 5, found 13 and 9), the draft on never-seen inputs (said +2.5, found -0.6 and +0.6, both unclear), the saving from pruning (said 20%, found 30%).

# Files
PREREG.md, written_before.txt, jobs.txt (code: ../step13_reads_all_inputs/grow7.py), analyze.py, recount.py, results.txt, recount.txt, raw_runs_seeds1100-1111.tar.gz.
