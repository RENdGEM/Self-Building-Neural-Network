---
name: SENET on AlexNet's filters and CORe50, result
description: A plain fixed layer beat SENET; all three rules failed. 340 test runs, 25 December 2026
---
# Result
On AlexNet's frozen convolution features of CORe50, SENET did not beat a fixed head. Rules in PREREG.md, table in results12.txt, second count in recount12.txt.

| Stream and measure (10 orders) | Best fixed | SENET | SENET minus fixed, 95% | SENET as it was (30x64) minus fixed |
|---|---|---|---|---|
| settings cycle, running score (rule 1) | 256: 92.39 | 89.45 | -2.94 [-3.03, -2.84] | -8.60 |
| new objects in groups, end test (rule 2) | linear: 12.19 | 12.06 | -0.12 [-1.55, +1.30] | -4.69 |
| one setting after another, end test (rule 3) | 256: 50.40 | 45.43 | -4.97 [-5.74, -4.20] | -10.06 |
| one setting after another, running score | 256: 93.43 | 91.21 | -2.22 [-2.28, -2.15] | -5.97 |

All four forecasts fell inside their ranges; the practice runs had been seen.
Computation: SENET's best setting used more than the best fixed head in every row (511 against 217, 65 against 41, 310 against 217 billion multiply-adds). The small "as it was" SENET at about 25 billion sits near the curve of small fixed heads (+0.2 to -3.5); do not read that as a lead, a single linear layer costs 41 billion and scores 90.7 on the cycle stream.

# The cheap room test (PREREG_room.md, test.jsonl)
Gain from going back to the best of 40 stored copies of a fixed head: shuffled -0.2 to -0.3, settings in turn +0.1 to +0.2, cycle +1.2 to +1.7 (forecast +0.2, too low), new objects 0.0. End-test gap to shuffled training, linear head: 5.5, 1.9, 40.6 points.

# Why, as far as practice shows (not tested by rule)
Own neurons per setting (gate 1) lowers the end test by about 4 to 8 points against gate 0: the objects stay the same and only surroundings change, so splitting neurons by setting splits the data. Idle removal made little difference.

# Limits
AlexNet weights from PyTorch (2014 one-column version), 128x128 pictures not scaled to 224. Copy of CORe50 from Hugging Face nhuy165/core50-sessions: all 164,866 file names, objects and sessions match the official list; pixels not compared. SENET for ordinary streams (sen4.py), not the Step 10 to 13 repairs, no surprise rule on either side. Test sessions 3, 7, 10 were used to choose settings for both sides. Nothing checked by anyone outside.

# To repeat
get.py (needs alex.onnx from extract.py), then room50.py DIR tune/test, run50.py DIR tune, tune2, test, analyze12.py DIR.
