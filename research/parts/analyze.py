"""python3 analyze.py RUNS_DIR   RUNS_DIR/<digits|clothing>/<network>/*.json. Paired differences, 95% t intervals over 12 seeds. Rules: PREREG.md"""
import glob, json, os, sys
import numpy as np
S = list(range(1100, 1112)); K = ('first3k', 'whole', 'late', 'ret', 'never'); L = {}
def ci(d): h = 2.201 * d.std(ddof=1) / 12 ** .5; return d.mean(), d.mean() - h, d.mean() + h
for name in ('digits', 'clothing'):
    R = {}
    for p in glob.glob(f'{sys.argv[1]}/{name}/*/*.json'):
        r = json.load(open(p)); b = np.array(r['accs']).mean(1) * 100 / 16; assert len(b) == 360
        R.setdefault(os.path.basename(os.path.dirname(p)), {})[r['seed']] = dict(first3k=b[:30].mean(), whole=b.mean(), late=b[-120:].mean(), ret=b[-120::10].mean(), never=np.mean(r['extra']['new']), gops=r['ops'][-1] / 1e9, w=r['end_w'], n1=r['Hend'][0], n2=r['Hend'][1], peak=r['wmax'])
    assert len(R) == 6 and all(sorted(v) == S for v in R.values())
    v = lambda a, k: np.array([R[a][s][k] for s in S])
    print(f'\n===== {name} =====\n' + f"{'':12s}" + ''.join(f'{k:>9s}' for k in K) + '     cost   weights    peak   neurons at the end')
    for a in ('v1', 'noprune', 'nodraft', 'notrace', 'nosurprise', 'r34x46'):
        print(f'{a:12s}' + ''.join(f'{v(a, k).mean():9.2f}' for k in K) + f"{v(a, 'gops').mean():9.2f}{v(a, 'w').mean():10.0f}{v(a, 'peak').mean():8.0f}   {v(a, 'n1').mean():.0f} x {v(a, 'n2').mean():.0f}")
    print()
    for a in ('noprune', 'nodraft', 'notrace', 'nosurprise', 'r34x46'):
        c = {k: ci(v('v1', k) - v(a, k)) for k in K}; L.setdefault(a, []).append(c['whole'][1] > 0)
        print(f'v1 - {a:10s} ' + ' | '.join('%s %+.2f [%+.2f, %+.2f]' % ((k,) + c[k]) for k in K) + f" | cost {v('v1', 'gops').mean() / v(a, 'gops').mean():.2f}, ahead in {int((v('v1', 'whole') > v(a, 'whole')).sum())} of 12")
print('\nAdds accuracy over the whole training on digits, clothing:'); [print(f'  {a}:', *x) for a, x in L.items()]
