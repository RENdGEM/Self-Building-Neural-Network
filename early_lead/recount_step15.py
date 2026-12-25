"""Second count of Step 15 from the raw files, written apart from analyze_step15.py. python3 recount_step15.py ROOT"""
import os, sys, json, math, statistics as st
root = sys.argv[1]
def runs(folder):
    d = {}
    for net in os.listdir(os.path.join(root, folder)):
        q = os.path.join(root, folder, net)
        if os.path.isdir(q): d[net] = {json.load(open(os.path.join(q, x)))['seed']: json.load(open(os.path.join(q, x))) for x in os.listdir(q) if x.endswith('.json')}
    return d
def points(run, a, b, keep=lambda t: True):          # accuracy in percent over the steps a..b-1 that pass keep
    flat = [v for block in run['accs'] for v in block]; z = [flat[t] for t in range(a, b) if keep(t)]; return 100 * sum(z) / (16 * len(z))
def line(txt, xs):
    n = len(xs); m = st.fmean(xs); h = {12: 2.200985, 24: 2.068658}[n] * st.stdev(xs) / math.sqrt(n); print(f'  {txt:62s} n={n} {m:+.2f} [{m - h:+.2f}, {m + h:+.2f}] ahead {sum(x > 0 for x in xs)}')
for k, name in (('d', 'DIGITS'), ('f', 'CLOTHING')):
    lo, sh, b, fr = runs('long' + k), runs('short' + k), runs('b' + k), runs('frozen' + k); print(name, {q: {a: len(v) for a, v in x.items()} for q, x in (('long', lo), ('short', sh), ('b', b), ('frozen', fr))})
    for r in ('r42', 'r74'):
        me, it = {**lo['senet'], **sh['senet']}, {**lo[r], **sh[r]}; S = sorted(me); diff = lambda X, Y, *a: [points(X[s], *a) - points(Y[s], *a) for s in S]
        line(f'A, {r}, steps 0-3,000', diff(me, it, 0, 3000)); line(f'A, {r}, steps 3,000-6,000', diff(me, it, 3000, 6000)); line(f'A, {r}, first 100 after a return', diff(me, it, 3000, 6000, lambda t: t % 1000 < 100))
        line(f'B, {r}, steps 0-3,000', diff(b['senet'], b[r], 0, 3000)); line(f'B, {r}, steps 3,000-6,000', diff(b['senet'], b[r], 3000, 6000)); line(f'B, {r}, first 100 after a return', diff(b['senet'], b[r], 1500, 6000, lambda t: t % 500 < 100))
        fz = lambda X, s, sets: st.fmean([v for q in sets for rep in X[s]['hprobe'][q] for v in rep]) * 100
        line(f'frozen, {r}, two sets left earlier', [fz(fr['senet'], s, '01') - fz(fr[r], s, '01') for s in S]); line(f'frozen, {r}, never seen', [fz(fr['senet'], s, '3') - fz(fr[r], s, '3') for s in S])
        print('   computation, first 3,000: A %.2f, B %.2f' % tuple(st.fmean([X[s]['ops'][29] / Y[s]['ops'][29] for s in S]) for X, Y in ((me, it), (b['senet'], b[r]))))
    for r in ('r42', 'r50l', 'r74'):
        S = sorted(lo['senet']); line(f'whole, {r}', [points(lo['senet'][s], 0, 36000) - points(lo[r][s], 0, 36000) for s in S]); line(f'never-seen set at the end, {r}', [st.fmean(lo['senet'][s]['extra']['new']) - st.fmean(lo[r][s]['extra']['new']) for s in S]); print('   total computation %.3f' % st.fmean([lo['senet'][s]['ops'][-1] / lo[r][s]['ops'][-1] for s in S]))
    e = [points(lo['senet'][s], 3000, 6000) - points(lo['r42'][s], 3000, 6000) for s in S]; l = [points(lo['senet'][s], 24000, 36000) - points(lo['r42'][s], 24000, 36000) for s in S]; line('12 long runs, r42, steps 3,000-6,000', e); line('12 long runs, r42, steps 24,000-36,000', l); print('   share %.2f' % (st.fmean(e) / st.fmean(l)))
