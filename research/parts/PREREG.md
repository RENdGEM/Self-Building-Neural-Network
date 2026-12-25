---
name: What each part of SENET-P version 1 is worth
description: Rules and forecasts written before the runs, 25 December 2026, 08:38 UTC
---
# Why
Version 1 of SENET-P (the small network of Step 13) is being released with a build guide. The guide has to say what each part is worth in THIS version. Older ablations were made on older versions. So: take one part out at a time.

# Networks (36,000 steps, stream mix, seeds 1100 to 1111, never used before, digits and clothing, 144 runs)
v1 (Step 13 "small"), noprune (nothing is ever removed), nodraft, notrace (removed neurons leave no trace in the layer norm), nosurprise (constant step sizes), r34x46 (the rigid rival, same settings as Step 13). Code: grow7.py of Step 13, unchanged. The settings are v1's; they were not tuned again for the versions with a part missing, so a part's worth may be overstated.

# Rules (v1 minus the version without the part, paired 95% t intervals over 12 seeds)
1. A part "adds accuracy" only if the lower end is above 0 over the whole training on BOTH image sets.
2. Pruning: if it does not pass rule 1, the release and the guide say that pruning in version 1 saves weights and computation, not accuracy.
3. The lead of v1 over r34x46 repeats if the lower end is above 0 on both image sets.

# Forecasts, points over the whole training (digits, clothing)
- pruning: +0.3 [-0.3, 0.9], +0.4 [-0.1, 0.9]; computation of v1 about 0.8 of noprune; after returns -0.3
- draft: +0.2 [-0.1, 0.5] on both; never-seen set +2.5 [1, 4]
- trace: 0.0 [-0.4, 0.4] on both
- surprise: +5 [3.5, 7] on both
- lead over r34x46: +1.3 [0.9, 1.7], +1.1 [0.7, 1.5]
