"""Builds the results table from runs/ and writes per_seed.csv. python results/make_table.py [RUNS]"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from senet_p.cli import interval           # noqa: E402
from senet_p.config import PRESETS         # noqa: E402
from senet_p.experiment import scores      # noqa: E402

runs, here = Path(sys.argv[1] if len(sys.argv) > 1 else "runs"), Path(__file__).parent
S = {(d.parent.name, d.name): {int(p.stem): scores(json.loads(p.read_text())) for p in sorted(d.glob("*.json"))}
     for d in sorted(runs.glob("*/*"))}
missing = [f"{d}/{n}" for d in ("digits", "clothing") for n in PRESETS if (d, n) not in S]
if missing:
    raise SystemExit(f"No runs under {runs} for: {', '.join(missing)}. Run `make reproduce` first.")
with open(here / "per_seed.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    names = list(next(iter(next(iter(S.values())).values())))
    w.writerow(["data", "network", "seed", *names])
    for (data, net), seeds in sorted(S.items()):
        for seed, s in sorted(seeds.items()):
            w.writerow([data, net, seed, *(f"{s[k]:.3f}" for k in names)])

ROWS = [("small", "rigid-34x46", "equal cost"), ("small", "rigid-28x67", "equal cost"), ("small", "rigid-46x54", "as many weights as at the end"),
        ("small", "rigid-58x64", "as many weights as at the peak"), ("large", "rigid-80x100", "equal cost"), ("large", "rigid-100x70", "equal cost")]
for data in ("digits", "clothing"):
    print(f"\n### {data.capitalize()}\n")
    print("| SENET-P minus | whole training | first 3,000 steps | after a return | never-seen inputs | computation | seeds ahead |")
    print("|---|---|---|---|---|---|---|")
    for a, b, why in ROWS:
        A, B = S[data, a], S[data, b]
        seeds = sorted(set(A) & set(B))
        cells = []
        for k in ("whole", "first_3000", "after_return", "never_seen"):
            m, lo, hi = interval(np.array([A[s][k] - B[s][k] for s in seeds]))
            cells.append(f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        cost = np.mean([A[s]["giga_multiply_adds"] for s in seeds]) / np.mean([B[s]["giga_multiply_adds"] for s in seeds])
        ahead = sum(A[s]["whole"] > B[s]["whole"] for s in seeds)
        print(f"| {a}, {b} ({why}) | " + " | ".join(cells) + f" | {cost:.2f} | {ahead} of {len(seeds)} |")
