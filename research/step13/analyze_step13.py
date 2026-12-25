"""Step 13. python3 analyze_step13.py DIGITS_DIR CLOTHING_DIR   <dir>/<network>/*.json, one file per seed. Paired differences, 95% t intervals over 12 seeds. Rules: PREREG.md"""
import glob, json, os, sys
import numpy as np
S = list(range(1024, 1036)); K = ('first3k', 'whole', 'late', 'ret', 'never'); V = {k: [] for k in range(1, 7)}
def ci(d): h = 2.201 * d.std(0, ddof=1) / 12 ** .5; m = d.mean(0); return m, m - h, m + h
for name, D in zip(('digits', 'clothing'), sys.argv[1:3]):
    R = {}
    for p in sorted(glob.glob(f'{D}/*/*.json')):
        r = json.load(open(p)); b = np.array(r['accs']).mean(1) * 100 / 16; assert len(b) == 360
        R.setdefault(os.path.basename(os.path.dirname(p)), {})[r['seed']] = dict(first3k=b[:30].mean(), whole=b.mean(), late=b[-120:].mean(), ret=b[-120::10].mean(), never=np.mean(r['extra']['new']), gops=r['ops'][-1] / 1e9, curve=b.reshape(-1, 30).mean(1), stay=b.reshape(36, 10)[12:].mean(0), reads=np.mean(r['reads']), h=r['Hend'])
    assert len(R) == 7 and all(sorted(v) == S for v in R.values()), {k: len(v) for k, v in R.items()}
    v = lambda a, k: np.array([R[a][s][k] for s in S])
    print(f'\n===== {name} =====\n' + f"{'':14s}" + ''.join(f'{k:>9s}' for k in K + ('gops', 'reads')) + '   neurons at the end')
    for a in sorted(R, key=lambda a: -v(a, 'whole').mean()): print(f'{a:14s}' + ''.join(f'{v(a, k).mean():9.2f}' for k in K + ('gops', 'reads')) + '   %.0f x %.0f' % tuple(v(a, 'h').mean(0)))
    def cmp(a, b):
        c = {k: ci(v(a, k) - v(b, k)) for k in K}; cost = v(a, 'gops').mean() / v(b, 'gops').mean()
        print(f'\n{a} - {b}: ' + ' | '.join('%s %+.2f [%+.2f, %+.2f]' % ((k,) + c[k]) for k in K) + f" | mean cost {cost:.3f}, ahead in {int((v(a, 'whole') > v(b, 'whole')).sum())} of 12")
        print('   per 3,000 steps:', ' '.join('%+.1f' % x for x in ci(v(a, 'curve') - v(b, 'curve'))[0])); print('   by 100 steps within a stay:', ' '.join('%+.1f' % x for x in ci(v(a, 'stay') - v(b, 'stay'))[0])); return c, cost
    s1, s2 = cmp('small', 'r34x46'), cmp('small', 'r28x67'); l1, l2 = cmp('large', 'r80x100'), cmp('large', 'r100x70'); f = cmp('small', 'small_nofill'); cmp('r34x46', 'r28x67'); cmp('small', 'r80x100')
    V[1].append(all(x[0]['whole'][1] > 0 for x in (s1, s2)) and s1[1] <= 1); V[2].append(all(x[0]['whole'][1] > 0 for x in (l1, l2)) and l1[1] <= 1.02)
    V[3].append(f[0]['whole'][1] > .5 if name == 'digits' else f[0]['whole'][1] > -.3); V[4].append(s1[0]['first3k'][1] > 0)
    V[5].append(all(x[0]['ret'][1] > 1 for x in (s1, s2, l1, l2))); V[6].append(all(x[0]['never'][1] > -1 for x in (s1, s2, l1, l2)))
print('\nRules (digits, clothing):'); [print(f'  {k}:', *['passed' if x else 'FAILED' for x in V[k]]) for k in V]
