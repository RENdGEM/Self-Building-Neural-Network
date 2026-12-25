---
name: Result, the S.E.N. on public changing data
description: Verdicts, tables, reasons, audit, limits. Tested 24 December 2026, finished and audited 25 December
---
# The S.E.N. does not keep its lead on public data that we did not build
On all three public streams of the planned test, and on Rialto afterwards (section 7), a rigid (fixed) network, tuned with the same effort, was ahead. Rules 2 and 3 failed on every stream, so by the rule written before the test we stop saying that the S.E.N. leads outside streams whose useful inputs change. The project's newer versions (Steps 10 and 11) do not change this on INSECTS, and Step 11 does not on Rialto. A blind recount from the raw runs by a second Claude agent agrees with every number in the first table.

# 1. The planned test (rules in PREREG.md, 15:03 UTC, before any run)
Accuracy over the last nine tenths of each stream, 10 seeds, paired 95% intervals.

| Stream | Best rigid (chosen on the first tenth) | S.E.N. | Rule 2: difference | Rule 3: difference at equal computation |
|---|---|---|---|---|
| Covertype, original order, 581,012 examples | 94.83 | 87.30 | -7.52 [-8.17, -6.88] | -6.75 [-7.39, -6.11] |
| the same S.E.N., nothing removed | 94.83 | 94.56 | -0.26 [-0.29, -0.24] | -0.01 [-0.06, +0.04] |
| INSECTS incremental-reoccurring, 79,986 | 81.10 | 80.95 | -0.16 [-0.23, -0.08] | -0.20 [-0.25, -0.14] |
| INSECTS abrupt, 52,848 | 77.82 | 77.42 | -0.40 [-0.44, -0.36] | -0.07 [-0.11, -0.03] |

- Rule 1, does the unchanged Step 9 network grow? Yes, in 10 of 10 seeds on all three. It loses to a plain rigid 30x64 with the same settings: 74.33 against 81.00, 77.76 against 79.75, 74.48 against 76.30 (learning rate 1.0, far from the best here; at 0.1 on INSECTS it is 1.6 to 1.8 behind).
- Rule 4, does it matter WHEN the network grows? Repaired after the audit so that both sides keep all neurons active: +0.15 [0.10, 0.20] on INSECTS abrupt, +0.01 [-0.03, 0.05] on reoccurring, -0.11 [-0.14, -0.07] on Covertype. In short: hardly.
- Rule 5, does the lead need the original order? Failed on all three. It also says little, because the S.E.N. never grows on shuffled data.
- Removing idle neurons helped by 0.10 on both INSECTS streams. On Covertype the same rule cut layer 2 from 100 neurons to 4 and cost 7.3 points. "Under a tenth of the average" has no floor when a few neurons carry most of the score.

# 2. Later versions on INSECTS (exploratory: these streams had been seen; batch 16, best rate of each network, seeds 4 to 10)
| Network | reoccurring | abrupt |
|---|---|---|
| Step 10 repaired S.E.N. minus the fixed 44x100 with the same repair | -0.61 [-0.73, -0.48] | -0.43 [-0.58, -0.28] |
| Step 11 S.E.N. minus rigid 28x67 with the surprise rule (equal cost) | -0.23 [-0.32, -0.14] | -0.21 [-0.30, -0.12] |
| Step 11 S.E.N. minus rigid 28x67 without it | -0.51 [-0.60, -0.43] | +0.02 [-0.17, +0.21] |
| Step 11 S.E.N. minus rigid 44x100 with the surprise rule | -0.40 [-0.45, -0.35] | -0.39 [-0.52, -0.26] |

The surprise rule itself, worth 8 to 12 points on our own streams, is worth -0.3 and +0.2 here.

# 3. Why (exploratory, made after the result)
**There is nothing to remember on these streams.** room.py stores 40 copies of the rigid network and always goes back to the copy that did best on the last 500 examples. Gain: Covertype -0.01, INSECTS reoccurring -0.01, abrupt -0.02. The rigid network relearns as fast as conditions return.

**Where there is room, our S.E.N. still does not take it, but a much simpler memory does.** Made-up stream, two label rules take turns every 8,000 examples and the inputs do not show it (conflict_sen.py, 8 seeds, every network with its best setting in hindsight):

| Network | Accuracy | Minus the best rigid (128x128) | Computation |
|---|---|---|---|
| Rigid 128x128 | 78.86 | | 5.1 |
| Rigid 30x64 | 77.41 | -1.45 [-1.94, -0.96] | 0.8 |
| S.E.N., notices changes in the inputs | 77.41, never grows | -1.45 [-1.94, -0.96] | 0.8 |
| S.E.N., notices jumps of the error | 78.11 | -0.76 [-1.15, -0.36] | 5.1 |
| Rigid 30x64 that stores whole copies and goes back to one when the error jumps | 80.77 | **+1.90 [+1.46, +2.35]** | 0.8 |

The last one went back to an old copy 8 times in 11 alarms. It needs memory for up to five networks of 30x64. On INSECTS it never found an older copy better and changed nothing (0.00, 2% more computation). It is an old idea: RCD (Goncalves and de Barros, 2013) and ECPF (arXiv 1905.08848) store old classifiers and reuse them.

**When the inputs do show the condition, one rigid network holds both rules at once** (dial.py): the S.E.N. was 0.3 to 1.0 behind at every strength of conflict. So a trigger that watches the inputs is squeezed from both sides: it sees the change exactly where a rigid network does not need help.

# 4. Audit (blind, a second Claude agent, not an outside opinion)
All numbers of section 1 recomputed with separate code; no use of an example before it is scored; computation counted the same way for both sides. Defects it found, and what I did:
1. Rule 4 compared networks with different settings on two streams. Repeated with equal settings, numbers above.
2. Removal was never tuned, and nothing grew in the tuning tenth, so the growth settings were chosen blind. Repeated with the answer key (best setting on the whole stream, 1 seed): INSECTS abrupt rigid 77.14, S.E.N. 76.66; reoccurring 80.40 and 80.28; Covertype 94.61 and 94.57, with a removal threshold ten times lower (0.01 instead of 0.1). Even with the answer key there is no lead, so tuning is not the reason.
3. The rigid size chosen on the first tenth of reoccurring is not its best one; against 256x128 the S.E.N. is 0.37 behind.

# 5. Limits
Seeds change only the starting weights; each stream is one recording. Tiny networks. Three public streams, two of them from the same insects. Sections 2 and 3 are exploratory. Computation leaves out bias, layer norm and copying.

# 6. Forecasts scored
- Planned test: 9 of 15 held. Rules 2 to 5: 8 of 12 ranges, all four misses on Covertype, where I did not foresee that removal would destroy layer 2. Growth: right on Covertype, wrong on INSECTS (I said none, it grew in every seed). The rigid network on INSECTS reoccurring: I said 66 to 75, it reached 81.1.
- Later versions on INSECTS: 4 of 4. Recall by alarm on INSECTS: 2 of 2. Made-up stream of section 3: 3 of 4 (I put the S.E.N. with the error trigger at -0.7 to 0.7, it was -0.76).
- dial.py: missed. I expected room and lead to grow with the conflict; both stayed at or below 0.

# 7. Rialto, the fourth public stream (25 December, rules written before the download)
The S.E.N. loses there too: -0.43 [-0.80, -0.06] in file order and -3.73 [-4.00, -3.46] with groups of ten shuffled. Recall by alarm loses by 2.7 (0.7 to 1.0 at equal computation), although a perfect filing system would gain 0.3 to 0.5. Step 11's S.E.N. is 6.9 to 7.2 behind a plain rigid 28x67. Details: rialto/RESULT_RIALTO.md. An earlier paper reports +4.7 from recall there, with a frozen network and stored examples.

# 8. Next
Not another public stream with the same network. Two ideas follow from the data, neither tested: (1) a removal threshold with a floor, because the present one can destroy a layer; (2) a trigger that watches the error, not the inputs, together with going back to stored neurons, on data where relearning is slow.
