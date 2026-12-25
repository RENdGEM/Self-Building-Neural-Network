"""python3 analyze_step15.py ROOT   ROOT/{long,short,b,frozen}{d,f}/<network>/*.json.  Rules: PREREG.md. Paired differences, 95% t intervals."""
import glob, json, sys
import numpy as np
root = sys.argv[1]; TQ = {12: 2.201, 24: 2.069}; V = {}
def load(d):
    out = {}
    for p in glob.glob(f'{root}/{d}/*/*.json'): r = json.load(open(p)); a = p.split('/')[-2]; assert r['seed'] not in out.setdefault(a, {}); out[a][r['seed']] = r
    return out
acc = lambda r: np.array(r['accs']).mean(1) * 100 / 16
def ci(x): x = np.asarray(x, float); h = TQ[len(x)] * x.std(ddof=1) / len(x) ** .5; return x.mean(), x.mean() - h, x.mean() + h
f = lambda c: '%+.2f [%+.2f, %+.2f]' % c
for k, name in (('d', 'digits'), ('f', 'clothing')):
    L, S, B, F = (load(x + k) for x in ('long', 'short', 'b', 'frozen')); lo, al = list(range(1200, 1212)), list(range(1200, 1224))
    assert all(sorted(L[a]) == lo for a in ('senet', 'r42', 'r50l', 'r74')) and all(sorted(S[a]) == al[12:] for a in ('senet', 'r42', 'r74')) and all(sorted(Q[a]) == al for Q in (B, F) for a in ('senet', 'r42', 'r74'))
    A = {a: {**L[a], **S[a]} for a in ('senet', 'r42', 'r74')}; dA = {b: np.array([acc(A['senet'][s])[:60] - acc(A[b][s])[:60] for s in al]) for b in ('r42', 'r74')}; dB = {b: np.array([acc(B['senet'][s]) - acc(B[b][s]) for s in al]) for b in ('r42', 'r74')}; dL = {b: np.array([acc(L['senet'][s]) - acc(L[b][s]) for s in lo]) for b in ('r42', 'r50l', 'r74')}
    cost = lambda Q, b, i, ss: np.mean([Q['senet'][s]['ops'][i] / Q[b][s]['ops'][i] for s in ss]); R = {}
    print(f'\n===== {name} =====')
    for b in dA:
        R['a1', b], R['a2', b], R['ret', b], R['b1', b], R['b2', b], R['bret', b] = ci(dA[b][:, :30].mean(1)), ci(dA[b][:, 30:].mean(1)), ci(dA[b][:, 30::10].mean(1)), ci(dB[b][:, :30].mean(1)), ci(dB[b][:, 30:].mean(1)), ci(dB[b][:, 15::5].mean(1))
        print(f"A minus {b}: first 3,000 {f(R['a1', b])}, 3,000-6,000 {f(R['a2', b])}, first 100 steps after returns {f(R['ret', b])} | computation first 3,000 {cost(A, b, 29, al):.2f}, first 6,000 {cost(A, b, 59, al):.2f} | by stay", dA[b].reshape(24, 6, 10).mean((0, 2)).round(2))
        print(f"B minus {b}: first 3,000 {f(R['b1', b])}, 3,000-6,000 {f(R['b2', b])}, first 100 steps after returns {f(R['bret', b])} | computation first 3,000 {cost(B, b, 29, al):.2f} | by stay", dB[b].reshape(24, 12, 5).mean((0, 2)).round(2))
        h = np.array([[100 * (np.mean(F['senet'][s]['hprobe'][str(q)]) - np.mean(F[b][s]['hprobe'][str(q)])) for q in range(4)] for s in al]); R['fr', b] = ci(h[:, :2].mean(1))
        print(f"Frozen at step 3,000 minus {b}: sets left earlier {f(R['fr', b])}, just used {f(ci(h[:, 2]))}, never seen {f(ci(h[:, 3]))}")
    print('Frozen accuracy (left 2,000 ago, 1,000 ago, just used, never seen):', {a: [round(float(np.mean([100 * np.mean(F[a][s]['hprobe'][str(q)]) for s in al])), 1) for q in range(4)] for a in F})
    for b in dL:
        R['w', b], R['n', b], R['c', b] = ci(dL[b].mean(1)), ci([np.mean(L['senet'][s]['extra']['new']) - np.mean(L[b][s]['extra']['new']) for s in lo]), cost(L, b, 359, lo)
        print(f"Whole minus {b}: {f(R['w', b])}, ahead in {(dL[b].mean(1) > 0).sum()} of 12, never-seen {f(R['n', b])}, total computation {R['c', b]:.3f} | per 3,000", dL[b].reshape(12, 12, 30).mean((0, 2)).round(1))
    e, l = dL['r42'][:, 30:60].mean(1), dL['r42'][:, 240:].mean(1); R['e'], sh = ci(e), e.mean() / l.mean(); print(f'Later lead early: 3,000-6,000 {f(R["e"])}, 24,000-36,000 {f(ci(l))}, share {sh:.2f}'); print('Sizes at the end', [L['senet'][s]['Hend'] for s in lo], 'peak weights', {a: round(np.mean([L[a][s]['wmax'] for s in lo])) for a in L})
    V[name] = [R['a1', 'r42'][1] > 0 and R['c', 'r42'] <= 1, R['e'][1] > 0 and sh >= 2 / 3, R['a2', 'r74'][1] > 0, R['b1', 'r74'][1] > 0, R['fr', 'r74'][1] > 0 and R['fr', 'r74'][0] >= 3, R['ret', 'r74'][1] > 0, all(R['w', b][1] > 0 and R['c', b] <= 1 for b in ('r42', 'r50l')), R['n', 'r42'][1] > -1]
print('\nRules (digits, clothing):')
for i, t in zip(('1', '2', '3a', '3b', '4a', '4b', '5', '6'), ('first 3,000 steps ahead at equal total cost', 'two thirds of the later lead by steps 3,000 to 6,000', 'equal early cost, stream A, 3,000 to 6,000', 'equal early cost, stream B, first 3,000', 'frozen memory check, 3 points', 'after returns, equal early cost', 'whole training, both rivals', 'never-seen set less than 1 behind')): print(f'  {i}. {t}:', *['passed' if V[n][('1', '2', '3a', '3b', '4a', '4b', '5', '6').index(i)] else 'FAILED' for n in V])
