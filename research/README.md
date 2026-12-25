# The record behind version 1

Rules were written before the runs. Failed rules are kept.

| Folder | Question | Answer |
|---|---|---|
| [`step13/`](step13/RESULT.md) | Does version 1 lead a tuned rigid network at equal cost? | Yes on this stream, on two image sets and at two sizes. Behind on inputs it has never seen |
| [`parts/`](parts/RESULT.md) | What is each part worth? | Pruning saves 30% of the computation and adds no accuracy. The surprise rule and the ghost trace add accuracy |
| [`public_data/`](public_data/RESULT.md) | Do earlier versions lead on public streams? | No, on none of four |
| [`pictures/`](pictures/RESULT.md) | Do they lead on features of a trained picture network (CORe50)? | No, on none of three tests |

`step13/grow7.py` is the original research script. Version 1 was rewritten from it, and [`results/`](../results/README.md) shows that both give the same numbers. The scripts and raw runs of the last two folders are not in this repository, because they tested earlier versions. "S.E.N.", "S.E.N.N." and "ours" in these files are older names of SENET.
