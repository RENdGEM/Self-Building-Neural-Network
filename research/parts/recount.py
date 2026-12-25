"""Second count without numpy and without code shared with analyze.py. python3 recount.py RUNS_DIR"""
import json, math, os, sys
def runs(d):
    return {r['seed']: r for f in os.listdir(d) for r in [json.load(open(os.path.join(d, f)))]}
for data in ('digits', 'clothing'):
    base = runs(f'{sys.argv[1]}/{data}/v1')
    for other in ('noprune', 'nodraft', 'notrace', 'nosurprise', 'r34x46'):
        o = runs(f'{sys.argv[1]}/{data}/{other}'); assert sorted(o) == sorted(base) == list(range(1100, 1112))
        acc = lambda r: 100 * sum(map(sum, r['accs'])) / (36000 * 16)
        d = [acc(base[s]) - acc(o[s]) for s in base]; m = sum(d) / 12; h = 2.201 * math.sqrt(sum((x - m) ** 2 for x in d) / 11 / 12)
        print(f"{data} v1 - {other}: {m:+.2f} [{m - h:+.2f}, {m + h:+.2f}] cost {sum(base[s]['ops'][-1] for s in base) / sum(o[s]['ops'][-1] for s in base):.2f} weights {sum(base[s]['end_w'] for s in base) / sum(o[s]['end_w'] for s in base):.2f}")
