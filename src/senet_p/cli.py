"""Command line: senet-p demo | run | compare"""
from __future__ import annotations

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):   # one thread is fastest at this size
    os.environ.setdefault(_name, "1")

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .config import PRESETS
from .data import load, synthetic
from .experiment import build, run, run_and_save, scores
from .stream import ChangingInputs

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201,
       15: 2.131, 19: 2.093, 23: 2.069}


def seed_list(text: str) -> list[int]:
    seeds = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        seeds += range(int(a), int(b or a) + 1)
    return seeds


def interval(d: np.ndarray) -> tuple[float, float, float]:
    """Mean of paired differences and its 95% t interval."""
    n = len(d)
    if n < 2:
        return float(d.mean()), math.nan, math.nan
    t = T95.get(n - 1) or 1.96 + 2.5 / (n - 1)
    half = t * d.std(ddof=1) / math.sqrt(n)
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def _job(args):
    preset, data, seed, out = args
    images, labels = load(data)
    return preset, seed, scores(run_and_save(preset, data, seed, images, labels, Path(out)))


def cmd_demo(a) -> None:
    """Three situations, one visit each and then a second one, on made-up patterns. No download, about ten seconds."""
    images, labels = synthetic()
    net, stream = build("small", 0), ChangingInputs(images, labels, 0, rounds=2)
    result = run(net, stream, never_seen=False)
    print("step   accuracy   neurons   recognised set   what happened")
    done = 0
    for i, hits in enumerate(result["hits_per_block"]):
        step = (i + 1) * 100
        new = [e for e in result["events"] if done < e[0] <= step]
        done = step
        grown = ", ".join(f"+{e[3]} in layer {e[2]}" for e in new if e[1] == "grow")
        pruned = sum(e[3] for e in new if e[1] == "prune")
        what = "; ".join(x for x in (grown, f"pruned {pruned}" if pruned else "") if x)
        s = result["recognised_set"][i]
        print(f"{step:5d}   {hits / 16:6.1f}%   {result['neurons'][i][0]:3d} x {result['neurons'][i][1]:<3d}  "
              f"{'unknown' if s < 0 else 'set ' + str(s):^14s}   {what}")


def cmd_run(a) -> None:
    load(a.data)                                               # download once, before the workers start
    jobs = [(a.preset, a.data, s, a.out) for s in seed_list(a.seeds)]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = []
        for preset, seed, s in pool.map(_job, jobs):
            rows.append(s)
            print(f"{preset} {a.data} seed {seed}: " + "  ".join(f"{k} {v:.2f}" for k, v in s.items()), flush=True)
    print("mean: " + "  ".join(f"{k} {np.mean([r[k] for r in rows]):.2f}" for k in rows[0]))


def cmd_compare(a) -> None:
    def read(preset):
        folder = Path(a.out) / a.data / preset
        return {int(p.stem): scores(json.loads(p.read_text())) for p in sorted(folder.glob("*.json"))}
    one, two = read(a.a), read(a.b)
    seeds = sorted(set(one) & set(two))
    if not seeds:
        raise SystemExit(f"no seeds in common under {a.out}/{a.data}. Run `senet-p run` for both first.")
    print(f"{a.a} minus {a.b} on {a.data}, {len(seeds)} paired seeds, points with 95% intervals")
    for k in ("whole", "first_3000", "last_12000", "after_return", "never_seen"):
        m, lo, hi = interval(np.array([one[s][k] - two[s][k] for s in seeds]))
        print(f"  {k:13s} {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    cost = np.mean([one[s]["giga_multiply_adds"] for s in seeds]) / np.mean([two[s]["giga_multiply_adds"] for s in seeds])
    ahead = sum(one[s]["whole"] > two[s]["whole"] for s in seeds)
    print(f"  computation   {cost:.2f} of the rival's, ahead in {ahead} of {len(seeds)} seeds")


def main() -> None:
    p = argparse.ArgumentParser(prog="senet-p", description=__doc__)
    sub = p.add_subparsers(required=True)
    d = sub.add_parser("demo", help="watch it grow and prune, no download")
    d.set_defaults(do=cmd_demo)
    r = sub.add_parser("run", help="run one preset on several seeds")
    r.add_argument("preset", choices=PRESETS)
    r.add_argument("--data", choices=("digits", "clothing"), default="digits")
    r.add_argument("--seeds", default="1024-1035", help="such as 1-4 or 1,5,9")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--out", default="runs")
    r.set_defaults(do=cmd_run)
    c = sub.add_parser("compare", help="paired differences between two presets that have been run")
    c.add_argument("a", choices=PRESETS)
    c.add_argument("b", choices=PRESETS)
    c.add_argument("--data", choices=("digits", "clothing"), default="digits")
    c.add_argument("--out", default="runs")
    c.set_defaults(do=cmd_compare)
    a = p.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
