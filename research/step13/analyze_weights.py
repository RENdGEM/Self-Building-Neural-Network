"""Rigid networks with as many stored weights as ours. python3 analyze_weights.py TEST_DIGITS EXTRA_DIGITS TEST_CLOTHING EXTRA_CLOTHING"""
import glob, json, sys
import numpy as np
S = range(1024, 1036); K = ('first3k', 'whole', 'late', 'ret', 'never')
def load(p):
    o = {}
    for q in glob.glob(p + '/*.json'):
        r = json.load(open(q)); b = np.array(r['accs']).mean(1) * 100 / 16; o[r['seed']] = dict(first3k=b[:30].mean(), whole=b.mean(), late=b[-120:].mean(), ret=b[-120::10].mean(), never=np.mean(r['extra']['new']), gops=r['ops'][-1] / 1e9, end=r['end_w'], peak=r['wmax'])
    assert sorted(o) == list(S), (p, len(o)); return o
def ci(d): h = 2.201 * d.std(ddof=1) / 12 ** .5; return '%+.2f [%+.2f, %+.2f]' % (d.mean(), d.mean() - h, d.mean() + h)
for name, T, X in (('digits', *sys.argv[1:3]), ('clothing', *sys.argv[3:5])):
    print('=====', name)
    for a, rs in (('small', ('r46x54', 'r58x64')), ('large', ('r128x96', 'r160x120'))):
        A = load(f'{T}/{a}')
        for b in rs:
            B = load(f'{X}/{b}'); m = lambda R, k: np.array([R[s][k] for s in S], float)
            print(f"{a} - {b}: " + ' | '.join(f'{k} {ci(m(A, k) - m(B, k))}' for k in K) + f" | weights {m(A, 'end').mean():.0f} at the end, {m(A, 'peak').mean():.0f} at the peak, against {m(B, 'end').mean():.0f} | cost {m(A, 'gops').mean() / m(B, 'gops').mean():.2f} | ahead in {int((m(A, 'whole') > m(B, 'whole')).sum())} of 12")
