"""Step 3: selective rewiring. Same stream as Step 2 (step2_changing_inputs/changing_inputs.py).

Net: 196-H1-H2-10, layer norm, weight decay 1e-4, batch 16, accuracy measured before each update.
Stream: 3 disjoint sets of 32 useful input lines x 5 label permutations, 1,000-step blocks, 4 cycles, 12,000 steps.
A set returns after 2,000 steps away. Lines that are not in use carry fresh noise (decoy=1: pixels of other random images).

Selector (every arm except dense, rigl, matched, oracles). For each input line it keeps a running mean per class and a running
variance (time constant 20 batches) and computes an F value: how much the line differs between classes, against chance. Lines with
F > th are on, the others are multiplied by 0. It sees inputs and labels only, never which set is in use or when it changes.
recall=1: a set of lines that stays on for about 75 steps is stored (one bit per line). A second, fast copy of the same statistics
(time constant 5 batches) judges each stored set as a whole; if its mean F passes tg, the whole set is switched on at once.

Arms
 dense       every connection, no selector                      dense_gate   the same with the selector
 rigl        Step 2's rule: drop the smallest 3%, grow by gradient, every 20 steps, no selector
 keep        selector, chooses CONNECTIONS: shared evenly over all lines that were ever useful; silent, not dropped, while a line is off
 neuron      selector, chooses NEURONS: each first-layer neuron belongs to one input set and is wired to that set only. Every 20 steps
             3% of the neurons may be rewired for the set in use: free ones first, then those of sets that hold more than an equal share,
             least squared weight first. All other neurons are left alone, and are silent while their set is away.
             A rewired neuron gets fresh random input weights and zero output weights.
 xdg_sparse  neuron without moving any connection (random wiring, neurons still belong to sets and are silent when away)
 xdg_dense   the same on a dense network
 matched, oracle_keep, dense_oracle   hand-set references
wipe=1: ablation of neuron. A returning set finds its connections but fresh weights.

Usage: python selective_rewiring.py OUTDIR job [job ...]     job = arm:H1xH2:lr:seed[:key=value...]
"""
import gzip, json, os, sys, time
import numpy as np

DATA = os.environ.get('MNIST_DIR', '/tmp/data')
def load():
    with gzip.open(f'{DATA}/train-images-idx3-ubyte.gz') as f:
        X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28).astype(np.float32) / 255.
    with gzip.open(f'{DATA}/train-labels-idx1-ubyte.gz') as f:
        Y = np.frombuffer(f.read(), np.uint8, offset=8).astype(np.int64)
    X = X.reshape(-1, 14, 2, 14, 2).mean((2, 4)).reshape(-1, 196)
    return (X - X.mean()) / X.std(), Y
X, Y = load(); LOG = None
BATCH, SEG, CYCLES, NIN = 16, 100, 4, 196

def ln(z):
    mu = z.mean(1, keepdims=True); v = z.var(1, keepdims=True)
    return (z - mu) / np.sqrt(v + 1e-5), v
def ln_b(d, zh, v):
    return (d - d.mean(1, keepdims=True) - zh * (d * zh).mean(1, keepdims=True)) / np.sqrt(v + 1e-5)

def run(arm, H, lr, seed, beta=.95, th=4., frac=.03, init='zero', decoy=0, budget=17280, recall=0, bfast=.8, tg=1.6, reserve=0., wipe=0, stream='sep', sel=2, th2=1.5, rel=.85, mar=.15, pw=0., og=1, owk=1, fit=1, borrow=0, ns=16, nw=64, lo=.05, hi=.3, grow=0, gh=0, keepin=0, cycles=CYCLES, grace=0, until=0, swap=0, copy=0, fill=0, hprobe=0, shr=0, draft=0, ghost=0, gain=1., mask=0, gstep=0., ghid=0., gfast=.2, gslow=.002, hs=1., act='relu', ph=(1+5**.5)/2, npc='', tau=.1, rnd=0, lay=3, win=30, cap=.05, regrow=1, stop=0, yoke=None, score='taylor', agg='max', norm=0, core=0., mass=0., slow=1., cw=0., fake=0, census=0, ub=.99, sp=.5, floor=4, rep=0, rn=16, rk=500, rw=1., rc=0., dinit=0., quick=0, ghn=None, gnt=900, hsn=1., inh=0, wake=0, pre=0, heads=0, hj=1.5, hr=.5, hw=5, xup=0, xk=100, xc=1., xu=0, xf=1, xl=1., xg=0, reps=2, floor2=0):
    H, H2 = (H if isinstance(H, tuple) else (H, H)); xdg = arm in ('xdg_dense', 'xdg_sparse'); neur = arm == 'neuron' or xdg
    dense = arm.startswith('dense') or arm == 'xdg_dense'; gated = arm in ('dense_gate', 'static_gate', 'keep', 'now', 'neuron') or xdg; oracle = arm in ('oracle_keep', 'dense_oracle')
    moves = arm in ('rigl', 'keep', 'now') or neur
    H0, H20 = H, H2; Hlog = []; OPS = []; renv, rdata, rnet, rrew = [np.random.default_rng([seed, k]) for k in range(4)]
    SH = [(H, NIN), (H2, H), (10, H2)]; poss = [a * b for a, b in SH]
    dens = 1. if dense else budget / sum(poss)
    NE = [int(round(p * dens)) for p in poss]; dense0 = False
    if grow: NE = list(poss)                                        # the start neurons read every line
    elif neur and not dense: NE = [budget - poss[1] - poss[2], poss[1], poss[2]]
    src = renv.choice(np.argsort(-X.var(0))[:100], 32, replace=False); lines = renv.permutation(NIN)
    sets = [(lines[32 * i:32 * (i + 1)], renv.permutation(src)) for i in range(4)]
    LIN = [(s[0], np.zeros(0, int), None, None, s[1]) for s in sets]          # per set: strong lines, weak lines, weak pixels, weak share, strong pixels
    if stream != 'sep':
        top = np.argsort(-X.var(0))[:100]; px = np.concatenate([renv.permutation(top), renv.permutation(top)])[:NIN]; h = ns // 2; ch = [lines[h * i:h * (i + 1)] for i in range(4)]
        if stream == 'weak': strong = [lines[ns * i:ns * (i + 1)] for i in range(4)]
        else: strong = [np.concatenate([ch[0], ch[2]]), np.concatenate([ch[0], ch[1]]), np.concatenate([ch[1], ch[2]]), np.concatenate([np.concatenate(ch[:3])[renv.choice(3 * h, h, replace=False)], ch[3]])]
        LIN = []
        for l in strong:
            pm = np.concatenate([renv.permutation(top), renv.permutation(top)])[:NIN] if stream == 'conf' else px
            wk = renv.choice(np.setdiff1d(np.arange(NIN), l), nw, replace=False); sh = renv.uniform(lo, hi, nw).astype(np.float32)
            LIN.append((l, wk if stream != 'ovl' else wk[:0], pm[wk], sh, pm[l]))
        sets = [(L[0], L[4]) for L in LIN]
    SHR = 90; XM, XS = X.mean(0), X.std(0) + 1e-6
    envs = [(i // 5, renv.permutation(10)) for i in range(15)]
    order = [5 * st + int(j) for _ in range(cycles) for st in range(3) for _ in range(reps) for j in renv.permutation(5)]      # reps: how often each of the 5 label rules of a set is used per stay, so a stay lasts reps x 500 steps
    plab = [renv.permutation(10) for _ in range(5)]
    def rmask(shape, n, cols=None):
        m = np.zeros(shape, bool); o, i = shape; cols = np.arange(i) if cols is None else np.asarray(cols)
        pick = rnet.choice(o * len(cols), n, replace=False); m[pick // len(cols), cols[pick % len(cols)]] = True; return m
    sd = [np.sqrt(2. / (NE[l] / SH[l][0])) for l in range(3)]
    ini = lambda l, r=rnet: r.normal(0, sd[l], SH[l]).astype(np.float32)
    W = [ini(l) for l in range(3)]; M = [rmask(SH[l], NE[l]) for l in range(3)]; B = [np.zeros(a, np.float32) for a, _ in SH]
    if arm == 'oracle_keep': M[0] = rmask(SH[0], NE[0], np.concatenate([s[0] for s in sets[:3]]))
    if arm == 'matched': SM = [rmask(SH[0], NE[0], s[0]) for s in sets]
    for l in range(3): W[l] *= M[l]
    S = dict(cur=None, step=0, moved=0, G=np.zeros(SH[0], np.float32),
             C=np.zeros((NIN, 10)), Q=np.zeros(NIN), n=np.zeros(10), n2=0., on=np.ones(NIN, bool), U=np.zeros(NIN),
             fC=np.zeros((NIN, 10)), fQ=np.zeros(NIN), fn=np.zeros(10), fn2=0., groups=np.zeros((0, NIN), bool), P=np.zeros(NIN), gF=np.zeros((0, NIN)), gE=np.zeros(0), gn=np.zeros(0), gid=-1, hold=0, bad=0, t=0, own=np.full(H, -1), last=-1, lost=np.zeros(9, int), adds=[], ops=0., since=0, kills=[], short=0, env=None, slow=[np.ones(H, np.float32), np.ones(H2, np.float32)],
             u=[np.zeros(H), np.zeros(H2)], age=[np.zeros(H), np.zeros(H2)], seen=[np.zeros(H), np.zeros(H2)], born=[np.zeros(H), np.zeros(H2)],
             ring=[np.full((win, H), np.nan), np.full((win, H2), np.nan)], draft=None, fire=None, m=None, gs=[0, 0., 0.], vol=[], z2=None, ident=[np.arange(H), np.arange(H2)], lab=[np.random.default_rng([seed, 41 + q_]).random(n_) for q_, n_ in enumerate((H, H2))], coresize=[], Lf=2.3, Ls=2.3, bx=np.zeros((0, NIN), np.float32), by=np.zeros(0, int), bg=np.zeros(0, int), bseen=0, bh=np.zeros((0, 0), np.float32), bold=-1, HW=[], HB=[], hu=[], ha=0, hl=2.3, hc=0, hlog=[], xx=[], xy=[])
    XR = np.random.default_rng([seed, 53])
    RR, DR = np.random.default_rng([seed, 51]), np.random.default_rng([seed, 52])

    def switch(st):
        if arm == 'matched' and st != S['cur']: M[0] = SM[st]; W[0] = ini(0) * M[0]
        S['cur'] = st

    def fstat(C, Q, n, n2):
        """per line: variance between class means over variance within classes, about 1 when the line says nothing about the class"""
        tot = n.sum(); mu = C.sum(1) / tot; ok = n > .5
        between = ((C[:, ok] / n[ok] - mu[:, None]) ** 2 * n[ok]).sum(1) / tot
        within = np.maximum(Q / tot - mu ** 2 - between, 1e-6)
        return (between / 9) / (within * n2 / tot ** 2)

    def select(x, y):
        oh = np.zeros((BATCH, 10)); oh[np.arange(BATCH), y] = 1; xy, xx, c = x.T @ oh, (x ** 2).sum(0), oh.sum(0)
        S['C'] = beta * S['C'] + xy; S['Q'] = beta * S['Q'] + xx; S['n'] = beta * S['n'] + c; S['n2'] = beta ** 2 * S['n2'] + BATCH
        if recall:
            S['fC'] = bfast * S['fC'] + xy; S['fQ'] = bfast * S['fQ'] + xx; S['fn'] = bfast * S['fn'] + c; S['fn2'] = bfast ** 2 * S['fn2'] + BATCH
        S['t'] += 1
        if S['t'] <= 20: return
        if sel == 2: return select2()
        on = fstat(S['C'], S['Q'], S['n'], S['n2']) > th
        if on.sum() >= 4: S['on'] = on
        if recall:
            g = S['groups']; S['P'] += .03 * (on - S['P']); st = S['P'] > .9      # st: lines that were on for about 75 steps running
            if len(g):                                             # a stored group is judged as a whole, on the last few batches only
                sc = np.where(g, fstat(S['fC'], S['fQ'], S['fn'], S['fn2']), 0).sum(1) / g.sum(1); b = int(sc.argmax())
                if sc[b] > tg: S['on'] = g[b].copy()
            if S['t'] % 20 == 0 and st.sum() >= 8:                  # store a steady choice, or add its lines to the group it belongs to
                ov = (g & st).sum(1) if len(g) else np.zeros(1); b = int(ov.argmax())
                if ov[b] >= .5 * st.sum(): g[b] |= st
                elif len(g) < 8: S['groups'] = np.vstack([g, st])

    def select2():
        """sets may overlap and some lines are only weakly useful. Each stored set keeps a long-run mean of F per line (gF) and the
        fast mean F that its strong lines reach while it is in use (gE). A set is recognised when its strong lines reach rel of that."""
        F = fstat(S['C'], S['Q'], S['n'], S['n2']); on = F > th; S['P'] += .03 * (on - S['P']); st = S['P'] > .9
        gF = S['gF']; b = S['gid']; fF = fstat(S['fC'], S['fQ'], S['fn'], S['fn2'])
        if len(gF):                                                # keep the present set until another one explains the last batches better, or it has failed for 40 steps
            core = gF > th; sc = np.where(core, fF, 0).sum(1) / np.maximum(core.sum(1), 1); q = (sc - 1) / np.maximum(S['gE'] - 1, .2); w = int(q.argmax()); rl = rel - .2 * (S['gn'] < 150)      # a set seen for under 150 steps gets more slack
            S['bad'] = 0 if b >= 0 and q[b] > rl[b] else S['bad'] + 1
            if w != b and q[w] > rel and (b < 0 or q[w] > q[b] + mar): b = w; S['bad'] = 0
            elif S['bad'] > 40: b = -1
            old = S['gid']
            if old >= 0 and b != old and S['gn'][old] < 150:           # it did not last: forget it and free its neurons
                k = np.arange(len(gF)) != old; gF = S['gF'] = gF[k]; S['gE'] = S['gE'][k]; S['gn'] = S['gn'][k]; q = q[k]; sc = sc[k]; rl = rl[k]
                o = S['own']; S['own'] = np.where(o == SHR, SHR, np.where(o == old, -1, o - (o > old))); S['last'] = -2 if S['last'] == old else S['last'] - (S['last'] > old); b -= b > old; S['gid'] = -1; S['lastb'] = -2 if S.get('lastb', -1) == old else S.get('lastb', -1) - (S.get('lastb', -1) > old)
            if LOG is not None: LOG.append((S['cur'], b, q.round(2).tolist(), sc.round(2).tolist()))
        S['hold'] = S['hold'] + 1 if b == S['gid'] else 0; S['gid'] = b
        if b >= 0 and S['hold'] > 60 and q[b] > rl[b]:
            S['gn'][b] += 1; a = max(1 / S['gn'][b], 5e-4); gF[b] += a * (F - gF[b]); S['gE'][b] += max(a, .002) * (sc[b] - S['gE'][b])
        if b < 0 and S['t'] % 20 == 0 and st.sum() >= 8 and len(gF) < 8:
            jac = [(st & c).sum() / (st | c).sum() for c in gF > th] if len(gF) else [0]
            if max(jac) < .55:
                S['gF'] = np.vstack([gF, F]); S['gE'] = np.append(S['gE'], 1 + .85 * (fF[st].mean() - 1)); S['gn'] = np.append(S['gn'], 1.); S['gid'] = len(gF); S['hold'] = 0; b = S['gid']
        S['groups'] = S['gF'] > np.where(S['gn'] > 150, th2, th)[:, None]
        new = S['groups'][b] if b >= 0 and recall else on
        if new.sum() >= 4: S['on'] = new.copy()

    def rewire_rigl():
        m, w = M[0].ravel(), W[0].ravel(); act, off = np.flatnonzero(m), np.flatnonzero(~m); k = min(int(frac * NE[0]), len(off))
        if cw and S['step'] >= 100 * win:                           # cw: the connections of core neurons stay where they are, only the others are rewired
            free = ~core_of(np.roll(S['ring'][0], -((S['step'] // 100 - 1) % win) - 1, 0), cw); act, off = act[free[act // NIN]], off[free[off // NIN]]; k = min(int(frac * len(act)), len(off))
        if k == 0: return
        rem = act[np.argpartition(np.abs(w[act]), k - 1)[:k]]; new = off[np.argpartition(-np.abs(S['G'].ravel()[off]), k - 1)[:k]]
        m[rem] = False; w[rem] = 0; m[new] = True; w[new] = 0; S['moved'] += k

    def rewire_sel():
        L = (S['U'] > .2) if arm == 'keep' else S['on']
        if L.sum() == 0: return
        cnt = M[0].sum(0); tgt = np.where(L, min(H, NE[0] / L.sum()), 0)
        need = np.where(S['on'] & L, np.maximum(tgt - cnt, 0), 0).astype(int); spare = np.maximum(cnt - tgt, 0).astype(int)
        k = int(min(int(frac * NE[0]), need.sum(), spare.sum()))
        if k == 0: return
        i, j = np.nonzero(M[0]); c = spare[j] > 0; i, j = i[c], j[c]
        key = np.abs(W[0][i, j]) + 1e3 * L[j]                      # lines outside the shared list go first, then the smallest weights
        d = np.argpartition(key, k - 1)[:k] if k < len(key) else np.arange(len(key))
        ii, jj = np.nonzero(~M[0] & (need > 0)[None]); g = rrew.choice(len(ii), k, replace=False)
        M[0][i[d], j[d]] = False; W[0][i[d], j[d]] = 0
        M[0][ii[g], jj[g]] = True; W[0][ii[g], jj[g]] = 0 if init == 'zero' else rrew.normal(0, sd[0], k)
        S['moved'] += k

    def current():
        """which input group the lines that are on now belong to: a stored one, a new one that has been steady, or unknown (-1)"""
        if sel == 2: b = S['gid']; return (b, S['groups'][b]) if b >= 0 else (-1, None)
        on, g = S['on'], S['groups']; st = S['P'] > .9; ov = (g & on).sum(1) if len(g) else np.zeros(1); b = int(ov.argmax())
        if len(g) and ov[b] >= .5 * on.sum(): return b, g[b]
        return (len(g), st) if st.sum() >= 8 and (st & on).sum() >= .5 * on.sum() else (-1, None)

    def wipe_on_return():
        """ablation: when a stored group comes back, its neurons keep their connections but get fresh weights"""
        b = current()[0]
        if b >= 0 and b != S['last']:
            i = np.flatnonzero(S['own'] == b)
            if len(i) and S['last'] >= 0:
                W[0][i] = rrew.normal(0, sd[0], (len(i), NIN)) * M[0][i]; W[1][:, i] = rrew.normal(0, sd[1], (SH[1][0], len(i))); B[0][i] = 0
            S['last'] = b

    def refit():
        """the list of useful lines of a set improves while it is in use: connections of its own neurons that sit on lines outside
        the list move to missing lines on the list, at most frac of all first-layer connections at a time. Other neurons are untouched."""
        b, lin = current(); mine = np.flatnonzero(S['own'] == b)
        if b < 0 or not len(mine): return
        if fill:                                                    # fill=1: the neurons of a set read every line on its list. Lines that join the list are added with weight zero, lines that leave it are cut
            if inh and S['gn'][b] < gnt: return                     # inh=1: the list of a new set is short at first. Until the set has been in use for gnt steps its neurons keep the weights they were born with on all other lines, so a line that joins the list brings back what was learned on it
            W[0][mine] *= lin; S['moved'] += int((M[0][mine] != lin).sum()); M[0][mine] = lin; NE[0] = int(M[0].sum()); return
        m = M[0][mine]; bad, miss = m & ~lin, ~m & lin; k = np.minimum(bad.sum(1), miss.sum(1)); left = int(frac * NE[0])
        for i in rrew.permutation(np.flatnonzero(k)):
            q = min(int(k[i]), left)
            if q == 0: break
            a = rrew.choice(np.flatnonzero(bad[i]), q, replace=False); c = rrew.choice(np.flatnonzero(miss[i]), q, replace=False)
            M[0][mine[i], a] = False; W[0][mine[i], a] = 0; M[0][mine[i], c] = True; W[0][mine[i], c] = 0; left -= q; S['moved'] += q

    def share_of(ng):
        """how many first-layer neurons one input set may hold: a fixed number when the network grows, else an equal share of a fixed pool"""
        return H0 - shr if grow else int((1 - reserve) * H0 / ng)

    def add(q, k, b=-1, lin=None):
        """k new neurons for layer q. They read all their inputs with fresh weights and start with outgoing weights of zero, so what
        the network says does not change at once (apart from the layer norm). In layer 1 they belong to set b and read its lines only."""
        nonlocal H, H2
        w = rrew.normal(0, sd[q], (k, SH[q][1])).astype(np.float32); m = np.ones((k, SH[q][1]), bool)
        if lin is not None: m &= lin; w *= np.sqrt(NIN / max(lin.sum(), 1)).astype(np.float32) if dense0 else 1
        W[q] = np.vstack([W[q], w * m]); M[q] = np.vstack([M[q], m]); B[q] = np.append(B[q], np.zeros(k, np.float32))
        W[q + 1] = np.ascontiguousarray(np.hstack([W[q + 1], np.zeros((len(W[q + 1]), k), np.float32)])); M[q + 1] = np.ascontiguousarray(np.hstack([M[q + 1], np.ones((len(M[q + 1]), k), bool)]))
        nid = max([-1, *S['ident'][q].tolist(), *(a[3] for a in S['adds'] if a[1] == q + 1)]) + 1
        for k_, v in (('u', np.zeros(k)), ('age', np.zeros(k)), ('seen', np.zeros(k)), ('born', np.full(k, float(S['step']))), ('ident', np.arange(nid, nid + k)), ('slow', np.ones(k, np.float32)), ('lab', rrew.random(k))): S[k_][q] = np.append(S[k_][q], v)
        S['ring'][q] = np.hstack([S['ring'][q], np.full((win, k), np.nan)])
        if q == 0: S['own'] = np.append(S['own'], np.full(k, b)); S['G'] = np.vstack([S['G'], np.zeros((k, NIN), np.float32)]); H += k
        else: H2 += k; S['HW'] = [np.hstack([w, np.zeros((10, k), np.float32)]) for w in S['HW']]
        SH[:] = [(H, NIN), (H2, H), (10, H2)]; NE[:] = [int(m_.sum()) for m_ in M]; S['adds'].append((S['step'], q + 1, k, nid + k - 1))

    def restore():
        """draft: put the old neurons back as they were before the unknown inputs came"""
        d = S['draft']
        if d is None: return
        n = len(d[1]); o = d[3]; i = np.flatnonzero(o); W[0][i] = d[0][o]; M[0][i] = d[4][o]; B[0][i] = d[1][o]; W[1][:d[2].shape[0], i] = d[2][:, o]; S['draft'] = None

    def grow_for_set():
        """growth: the first time an input set is recognised it gets neurons of its own. The start neurons go to the first set and lose the
        connections to lines that say nothing there; every later set gets H0 new neurons, and layer 2 gets gh more. Neurons of other sets stay as they are."""
        b, lin = current()
        if b < 0: return
        own = S['own']; held = int((own == b).sum()) + int(S['lost'][b])
        if held >= H0 - shr: return
        free = np.flatnonzero(own < 0)
        if shr and not (own == SHR).any(): S["own"][free[:shr]] = SHR; free = free[shr:]      # shr: this many of the start neurons never belong to a set. They read every line that is on and learn in every step
        if len(free): S['own'][free] = b; M[0][free] &= lin | bool(inh); W[0][free] *= M[0][free]; NE[0] = int(M[0].sum()); return
        own = own.copy(); k = H0 - shr - held; have = [c for c in np.unique(own) if c >= 0 and c != b and c != SHR]
        add(0, k, b, lin | bool(inh)); S['since'] = 0
        if copy and have:                                           # copy=1: the new neurons start as copies of the neurons of the most similar set. Lines both sets use keep their weight, new lines get a fresh one, and the outgoing weights are copied too, because the originals are silent while the new set is in use
            G = S['groups']; s = max(have, key=lambda c: (G[c] & lin).sum() / (G[c] | lin).sum()); src = np.resize(np.flatnonzero(own == s), k); new = np.arange(H - k, H)
            if copy >= 3:                                           # copy=3: from all sets, the neurons whose weight on the lines of the new set, times their outgoing weight, is largest; copy=4: an equal share from every set
                old = np.flatnonzero((own >= 0) & (own != b) & (own != SHR)); val = ((W[0][old] * lin) ** 2).sum(1) * (W[1][:, old] ** 2).sum(0); rank = old[np.argsort(-val)]
                if copy == 4: rank = np.array([i for z in zip(*[[i for i in rank if own[i] == c][:max(1, int(np.ceil(k / len(have))))] for c in have]) for i in z] or rank)
                src = np.resize(rank, k)
            if copy == 5:                                           # copy=5: every neuron of the most similar set is copied once at most, the rest starts fresh. After removal a set can hold fewer than k neurons, and copy=1 then makes duplicates
                src = np.flatnonzero(own == s)[:k]
            if S['draft'] is not None:                              # draft: the new neurons are the ones that learned the new inputs best while the set was unknown; the old neurons get their old weights back
                old = np.flatnonzero(S['draft'][3][:H - k] if len(S['draft'][3]) >= H - k else np.ones(H - k, bool)); val = ((W[0][old] * lin) ** 2).sum(1) * (W[1][:, old] ** 2).sum(0); src = old[np.argsort(-val)][:k]
                if wake:
                    up = np.flatnonzero((own[:H - k] < 0) | (own[:H - k] == S.get('lastb', -1))); src = np.array([i for i in old[np.argsort(-val)] if i in set(up.tolist())], int)[:k] if len(up) else src
            new = new[:len(src)]
            both = M[0][src] & M[0][new]; W[0][new] = np.where(both, W[0][src], W[0][new] * (copy != 2)); B[0][new] = B[0][src]; W[1][:, new] = W[1][:, src]; restore()
        if gh and held == 0 and not S.get('pre'): add(1, gh)

    def rewire_neurons():
        """pick whole neurons and move only their connections. A neuron belongs to the input group it was last wired to (-1: free).
        Neurons of other groups are left alone. Each group may hold an equal share of (1 - reserve) of all neurons; a new group
        takes free neurons first, then the neurons of over-full groups that carry the least squared weight."""
        g, own = S['groups'], S['own']; b, lin = current()
        if b < 0: return
        ng = max(len(g), b + 1); quota = share_of(ng); held = np.bincount(own + 1, minlength=ng + 1)[1:] + S['lost'][:ng]
        k = min(max(1, int(frac * H)), quota - held[b])
        if k <= 0: return
        cost = (W[0] ** 2).sum(1) / (W[0] ** 2).sum() + (W[1] ** 2).sum(0) / (W[1] ** 2).sum()
        ok = own < 0
        if ok.sum() <= reserve * H: ok = (own >= 0) & (own != b) & (held[np.maximum(own, 0)] > quota)
        c = np.flatnonzero(ok)
        if len(c) == 0: return
        for i in c[np.argsort(cost[c])[:k]]:
            n = int(M[0][i].sum()); L = np.flatnonzero(lin); a = min(n, len(L)); pr = None
            if pw: pr = np.maximum(S['gF'][b][L] - 1, .05) ** pw; pr /= pr.sum()
            new = rrew.choice(L, a, replace=False, p=pr)
            if n > a: new = np.concatenate([new, rrew.choice(np.flatnonzero(~lin), n - a, replace=False)])
            if not xdg: M[0][i] = False; M[0][i, new] = True
            W[0][i] = rrew.normal(0, sd[0], NIN) * M[0][i]; W[1][:, i] = 0; B[0][i] = 0
            own[i] = b; S['moved'] += n; forget(0, i)

    n_ = np.arange(1, 11); fr, am = (ph ** n_ / n_ ** 2).astype(np.float32), (ph ** -n_.astype(float)).astype(np.float32)
    f_, df_ = {'relu': (lambda z: np.maximum(z, 0), lambda z: z > 0), 'leaky': (lambda z: np.where(z > 0, z, .3 * z), lambda z: np.where(z > 0, 1., .3).astype(np.float32)),
               'golden': (lambda z: sum(a * np.sin(z * b) for a, b in zip(am, fr)), lambda z: sum(a * b * np.cos(z * b) for a, b in zip(am, fr)))}[act]
    def ln2(z):
        """layer norm of layer 2. ghost: removed neurons leave their mean and square in the average, and that trace fades with time constant `ghost` steps"""
        if npc: S['z2'] = z
        if mask:                                                    # mask=1: a neuron that has not fired for some hundred steps is left out of the mean and the variance
            if S['fire'] is None or len(S['fire']) != z.shape[1]: S['fire'] = np.ones(z.shape[1], np.float32) if S['fire'] is None else np.append(S['fire'], np.ones(z.shape[1] - len(S['fire']), np.float32))
            m = S['m'] = S['fire'] > .05; n = m.sum(); mu = z[:, m].mean(1, keepdims=True); v = z[:, m].var(1, keepdims=True); zh = (z - mu) / np.sqrt(v + 1e-5)
            S['fire'] = .99 * S['fire'] + .01 * np.minimum(16 * (zh > 0).mean(0), 1); return zh, v
        g = S['gs']
        if not g[0]: return ln(z)
        n = z.shape[1] + g[0]; mu = (z.sum(1, keepdims=True) + g[1]) / n; v = ((z ** 2).sum(1, keepdims=True) + g[2]) / n - mu ** 2
        return (z - mu) / np.sqrt(v + 1e-5), v
    def ln2_b(d, zh, v):
        if mask: m = S['m']; n = m.sum(); return (d - m * (d.sum(1, keepdims=True) + zh * (d * zh).sum(1, keepdims=True)) / n) / np.sqrt(v + 1e-5)
        g = S['gs']
        if not g[0]: return ln_b(d, zh, v)
        n = zh.shape[1] + g[0]; return (d - d.sum(1, keepdims=True) / n - zh * (d * zh).sum(1, keepdims=True) / n) / np.sqrt(v + 1e-5)

    def pick():
        """stored examples (rigid network only). rep=1: rn of the examples of the last rk steps, emptied when surprise passes rc; rep=2: rn of a store of rk examples drawn evenly
        from everything seen; rep=3: the same store, only examples kept while the present input set was recognised; rep=4: only examples kept while another set was in use;
        rep=5: as 4, but no labels: the second hidden layer must answer to a stored example as it did when its set was last left (feature rehearsal, so reshuffled labels cannot disturb it)"""
        c = np.arange(len(S['by']))
        if rep == 3: c = np.flatnonzero(S['bg'] == S['gid']) if S['gid'] >= 0 else c[:0]
        if rep == 5: c = np.flatnonzero((S['bg'] != S['gid']) & (S['bg'] >= 0) & S['bok']) if S['gid'] >= 0 and len(c) else c[:0]
        if rep == 4: c = np.flatnonzero(S['bg'] != S['gid']) if S['gid'] >= 0 else c[:0]
        return RR.choice(c, rn, replace=len(c) < rn) if len(c) else c
    def feat(x): return ln(f_(ln(x @ W[0].T + B[0])[0]) @ W[1].T + B[1])[0]
    def keep_examples(x, y):
        if rep == 5:
            x = x * S['on']; g, b = S['gid'], S['bold']
            if not len(S['bh']): S['bh'] = np.zeros((rk, H2), np.float32); S['bok'] = np.zeros(0, bool)
            if g != b and b >= 0 and len(S['by']):                   # the set was left: its stored examples get the answers of the network as it is now
                i = np.flatnonzero(S['bg'] == b)
                if len(i): S['bh'][i] = feat(S['bx'][i]); S['bok'][i] = True; S['ops'] += len(i) * (int(S['on'].sum()) * H + H * H2)
            S['bold'] = g
            if g < 0: return
        if rep == 1: S['bx'] = np.vstack([S['bx'], x])[-rk * BATCH:]; S['by'] = np.append(S['by'], y)[-rk * BATCH:]; return
        for a, b in zip(x, y):
            S['bseen'] += 1
            if len(S['by']) < rk: S['bx'] = np.vstack([S['bx'], a[None]]); S['by'] = np.append(S['by'], b); S['bg'] = np.append(S['bg'], S['gid']); S['bok'] = np.append(S.get('bok', np.zeros(0, bool)), False)
            else:
                j = int(RR.integers(0, S['bseen']))
                if j < rk: S['bx'][j] = a; S['by'][j] = b; S['bg'][j] = S['gid']; S['bok'][j] = False

    def recall_head(h2, y, ls):
        """heads=N: up to N stored output layers. When the loss jumps above hj times its recent mean, the labels have probably changed their meaning. The output layer in use is put away as it was,
        and all stored ones are tried on the present batch. One whose loss is under hr times the present loss is taken into use, else the present one goes on as a new copy. For hw steps after a jump the others may still take over."""
        S['hc'] -= 1; g = S['gid'] if gated else -1
        if g >= 0 and g != S.get('hg', -1) and S['HW']: S['hc'] = max(S['hc'], hw)      # the input set was just recognised: only now can its stored output layers fit, so all are tried once more
        S['hg'] = g; jump = ls > hj * S['hl'] and S['hc'] <= 0
        if S.get('hnew'):                                            # a new copy was made at the last jump. If the loss was back to normal within hw steps, the jump was chance: the copy takes the place of its original
            S['hs'].append(ls)
            if len(S['hs']) == hw:
                if np.mean(S['hs']) < 1.25 * S['hprev']:
                    d = S['hfrom']; [S[k].pop(d) for k in ('HW', 'HB', 'hu')]; S['ha'] -= S['ha'] > d; S['hl'] = S['hprev']; S['hlog'].append((S['step'], -2, len(S['HW'])))
                S['hnew'] = False
        if not S['HW']: S['HW'] = [W[2].copy()]; S['HB'] = [B[2].copy()]; S['hu'] = [0]; S['hl'] = ls; S['ha'] = 0; return False
        if not jump and S['hc'] <= 0: S['hl'] += .1 * (ls - S['hl']); return False
        a = S['ha']
        if jump: S['HW'][a] = W[2].copy(); S['HB'][a] = B[2].copy(); S['hu'][a] = S['step']
        L = []
        for w, b in zip(S['HW'], S['HB']): o = h2 @ w.T + b; o = o - o.max(1, keepdims=True); L.append(float((np.log(np.exp(o).sum(1)) - o[np.arange(BATCH), y]).mean()))
        S['ops'] += len(L) * BATCH * 10 * W[2].shape[1]; L = np.array(L); L[a] = np.inf; b = int(L.argmin()); done = L[b] < hr * ls
        if jump: S['hc'] = hw
        if done:
            if not jump and S.get('hnew') and len(S['HW']) > 1: [S[k].pop(a) for k in ('HW', 'HB', 'hu')]; b -= b > a      # the copy made at the jump was not needed
            W[2] = S['HW'][b].copy(); B[2] = S['HB'][b].copy(); S['ha'] = b; S['hc'] = 0; S['hnew'] = False; S['hlog'].append((S['step'], b, len(S['HW'])))
        elif jump:
            if len(S['HW']) >= heads: d = int(np.argmin([u if i != a else np.inf for i, u in enumerate(S['hu'])])); S['HW'][d] = W[2].copy(); S['HB'][d] = B[2].copy()
            else: S['HW'].append(W[2].copy()); S['HB'].append(B[2].copy()); S['hu'].append(0); d = len(S['HW']) - 1
            S['ha'] = d; S['hu'][d] = S['step']; S['hnew'] = True; S['hprev'] = S['hl']; S['hs'] = []; S['hfrom'] = a; S['hl'] = ls; S['hlog'].append((S['step'], -1, len(S['HW'])))
        return done

    def step(env, rng, live=True):
        S['env'] = env; st, lp = env; lin, sp = sets[st]; idx = rng.integers(0, len(X), BATCH)
        if decoy: x = X[rng.integers(0, len(X), (BATCH, NIN)), dec]
        else: x = rng.normal(0, 1, (BATCH, NIN)).astype(np.float32)
        x[:, lin] = X[idx][:, sp]; y = lp[Y[idx]]
        wk, wp, sh = LIN[st][1:4]
        if len(wk): x[:, wk] = np.sqrt(sh) * ((X[idx][:, wp] - XM[wp]) / XS[wp]) + np.sqrt(1 - sh) * x[:, wk]
        raw = x
        if gated: x = x * S['on']
        if oracle: g = np.zeros(NIN, np.float32); g[lin] = 1; g[wk if owk else wk[:0]] = 1; x = x * g
        if neur:                                                    # a neuron whose inputs are all off is silent and left out of the layer norm
            live_in = (M[0] & S['on']).any(1)
            learn = None
            if borrow:                                              # a set that is unknown, or has under 80% of its share of neurons, may use all neurons but trains only free ones and its own
                own, cur = S['own'], current()[0]; full = cur >= 0 and (own == cur).sum() + S['lost'][cur] >= .8 * share_of(len(S['gn']))
                if full and S['since'] >= keepin: live_in = live_in & ((own == cur) | (own == SHR))
                else:
                    learn = (own < 0) | (own == cur) | (own == SHR)
                    if draft and (own >= 0).any():                   # unknown inputs: every neuron may learn, on a draft
                        if S['draft'] is None: S['draft'] = [W[0].copy(), B[0].copy(), W[1].copy(), (own >= 0) & (own != cur) & (own != SHR), M[0].copy()]; new_ = ~M[0]; M[0][:] = True if draft == 2 else M[0]; W[0] += (dinit * sd[0] * DR.standard_normal(W[0].shape) * new_).astype(np.float32) if dinit else 0      # dinit: size of the random weights on those lines, as a share of the size at birth; draft=2: the draft may also read lines the old neurons are not wired to; those weights start at zero
                        learn = np.ones(H, bool)
                        if pre and not S.get('pre'): add(1, gh); S['pre'] = True      # pre=1: the second layer gets its new neurons as soon as the inputs are unknown, not only when the new set is recognised
                        if wake:                                    # wake=1: only the neurons of the set that was in use last, and free ones, work on the draft. The others have been silent for long and their outgoing weights are out of date
                            up = (own < 0) | (own == S.get('lastb', -1))
                            if (live_in & up).any(): live_in = live_in & up
                if full: S['pre'] = False
                if full and S['draft'] is not None:
                    restore()
            elif xdg or og: own = S['own']; mine = (own < 0) | (own == current()[0]); live_in = live_in & mine if mine.any() else live_in
            A = np.flatnonzero(live_in); z1, v1 = ln(x @ W[0][A].T + B[0][A]); h1 = f_(z1); z2, v2 = ln2(h1 @ W[1][:, A].T + B[1]); h2 = f_(z2) * gain
        else: z1, v1 = ln(x @ W[0].T + B[0]); h1 = f_(z1); z2, v2 = ln2(h1 @ W[1].T + B[1]); h2 = f_(z2) * gain
        o = h2 @ W[2].T + B[2]; acc = float((o.argmax(1) == y).mean())
        if live:                                                    # multiply-adds of this step: forward, backward and update, 3 per connection and image; plus the selector and the scores
            a_ = len(A) if neur else H; first = (int((M[0][A] & S['on']).sum()) if neur else int(S['on'].sum()) * H) if gated else (NIN * H if dense or arm == 'rigl' else int(M[0].sum()))
            S['ops'] += 3 * BATCH * (first + a_ * H2 + 10 * H2) + (NIN * (4 * BATCH + 22 + 60) if gated else 0) + (2 * BATCH * (a_ + H2) if npc else 0); S['since'] += 1
        if heads:                                                    # the prediction was scored above, before the labels were used
            o_ = o - o.max(1, keepdims=True); l_ = float((np.log(np.exp(o_).sum(1)) - o_[np.arange(BATCH), y]).mean())
            if recall_head(h2, y, l_): o = h2 @ W[2].T + B[2]
        p = np.exp(o - o.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); p[np.arange(BATCH), y] -= 1; d3 = p / BATCH
        d2 = ln2_b((d3 @ W[2]) * gain * df_(z2), z2, v2); d1 = ln_b((d2 @ (W[1][:, A] if neur else W[1])) * df_(z1), z1, v1)
        gs = [d1.T @ x, d2.T @ h1, d3.T @ h2]
        if npc and live:                                            # first-order guess of the loss change if a neuron went silent, squared, averaged over images
            for q, (a_, h_, g_, Wo) in enumerate(((A if neur else np.arange(H), h1, d2 @ (W[1][:, A] if neur else W[1]), W[1][:, A] if neur else W[1]), (np.arange(H2), h2, d3 @ W[2], W[2]))):
                S['u'][q][a_] += (1 - ub) * (participation(h_, g_ * BATCH, Wo) - S['u'][q][a_]); S['age'][q][a_] += 1; S['seen'][q][a_] += 1
        if slow < 1 and live:                                       # core neurons (found at the last check) learn more slowly
            k = S['slow'][0][A] if neur else S['slow'][0]; gs[0] = gs[0] * k[:, None]; d1 = d1 * k; gs[1] = gs[1] * S['slow'][1][:, None]; d2 = d2 * S['slow'][1]
        if rep:                                                      # one more forward and backward pass over rn stored examples; its gradient, times rw, is added to that of the new ones
            i_ = pick()
            if len(i_) and rep == 5:
                xr = S['bx'][i_]; r1, q1 = ln(xr @ W[0].T + B[0]); k1 = f_(r1); r2, q2 = ln(k1 @ W[1].T + B[1])
                e2 = ln_b(rw * (r2 - S['bh'][i_]) / rn / H2, r2, q2); e1 = ln_b((e2 @ W[1]) * df_(r1), r1, q1); gs = [gs[0] + e1.T @ xr, gs[1] + e2.T @ k1, gs[2]]; d1, d2 = np.vstack([d1, e1]), np.vstack([d2, e2])
                if live: S['ops'] += 3 * rn * (first + H * H2)
            elif len(i_):
                xr, yr = S['bx'][i_] * S['on'], S['by'][i_]; r1, q1 = ln(xr @ W[0].T + B[0]); k1 = f_(r1); r2, q2 = ln(k1 @ W[1].T + B[1]); k2 = f_(r2) * gain; oo = k2 @ W[2].T + B[2]
                pr = np.exp(oo - oo.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True); pr[np.arange(rn), yr] -= 1; e3 = rw * pr / rn; e2 = ln_b((e3 @ W[2]) * gain * df_(r2), r2, q2); e1 = ln_b((e2 @ W[1]) * df_(r1), r1, q1)
                gs = [gs[0] + e1.T @ xr, gs[1] + e2.T @ k1, gs[2] + e3.T @ k2]; d1, d2, d3 = np.vstack([d1, e1]), np.vstack([d2, e2]), np.vstack([d3, e3])
                if live: S['ops'] += 3 * rn * (first + H * H2 + 10 * H2)
        lro = lrh = lr
        if gstep or ghid:                                            # surprise: recent loss = ph^m * long-run loss; output step * ph^(gstep m), hidden step * ph^(ghid m), each held between ph^-3 and ph^3
            ls = float(-np.log(np.maximum(1 + p[np.arange(BATCH), y], 1e-9)).mean()); S['Lf'] += gfast * (ls - S['Lf']); S['Ls'] += gslow * (ls - S['Ls']); m_ = np.log(S['Lf'] / S['Ls']) / np.log(ph)
            lro = lr * float(ph ** min(max(m_ * gstep, -3), 3)); young = gated and (S['gid'] < 0 or S['gn'][S['gid']] < gnt); lrh = lr * float(ph ** min(max(m_ * (ghid if ghn is None or not young else ghn), -3), 3)) * (hsn if young else 1.)      # ghn, hsn: exponent and factor of the hidden step while the input set is unknown or in its first gnt steps
            if rep == 1 and rc and m_ > rc: S['bx'] = S['bx'][:0]; S['by'] = S['by'][:0]
        if hs != 1 and neur and learn is None: lrh = lrh * hs            # hs: hidden step of a known set's own neurons, times this
        if S.get('frozen'): lrh = 0.                                 # frozen: only the output layer learns (memory check)
        if neur:
            if learn is not None: k = learn[A][:, None]; gs[0] = gs[0] * k; d1 = d1 * k.T; W[0][A] -= lrh * (gs[0] + 1e-4 * W[0][A] * k) * M[0][A]; B[0][A] -= lrh * d1.sum(0); W[1][:, A] -= lrh * (gs[1] + 1e-4 * W[1][:, A]) * (k.T if borrow == 2 else 1)
            else: W[0][A] -= lrh * (gs[0] + 1e-4 * W[0][A]) * M[0][A]; B[0][A] -= lrh * d1.sum(0); W[1][:, A] -= lrh * (gs[1] + 1e-4 * W[1][:, A])
            B[1] -= lrh * d2.sum(0)
            W[2] -= lro * (gs[2] + 1e-4 * W[2]); B[2] -= lro * d3.sum(0)
        else:
          for l, d in enumerate((d1, d2, d3)):
              W[l] -= (lro if l == 2 else lrh) * (gs[l] + 1e-4 * W[l]) * M[l]; B[l] -= (lro if l == 2 else lrh) * d.sum(0)
        if xup and not S.get('frozen'):                               # xup: extra updates per step on batches drawn from the last xk steps. The store is emptied when surprise passes xc, because the labels or the inputs have changed then. xu: only up to this step; xf: only every xf-th step
            if m_ > xc or S['ha'] != S.get('xha', 0) or S.get('hnew') != S.get('xhn'): S['xx'], S['xy'] = [], []      # also when another stored output layer was taken into use: the loss is low then, but the older examples carry the old labels
            S['xha'], S['xhn'] = S['ha'], S.get('hnew')
            S['xx'].append(raw); S['xy'].append(y); S['xx'], S['xy'] = S['xx'][-xk:], S['xy'][-xk:]
            if (not xu or S['step'] < xu) and (not xg or S['gid'] < 0 or S['gn'][S['gid']] < xg) and S['step'] % xf == 0:      # xg: only while the input set is unknown or has been in use for fewer than xg steps
                for _ in range(xup):
                    n_b = len(S['xy']); i_, j_ = XR.integers(0, n_b, BATCH), XR.integers(0, BATCH, BATCH); xb = np.stack([S['xx'][i][j] for i, j in zip(i_, j_)]); yb = np.array([S['xy'][i][j] for i, j in zip(i_, j_)])
                    if gated: xb = xb * S['on']
                    a = A if neur else np.arange(H); W1 = W[1][:, a] if neur else W[1]; r1, q1 = ln(xb @ (W[0][a] if neur else W[0]).T + B[0][a]); k1 = f_(r1); r2, q2 = ln2(k1 @ W1.T + B[1]); k2 = f_(r2) * gain; oo = k2 @ W[2].T + B[2]
                    pr = np.exp(oo - oo.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True); pr[np.arange(BATCH), yb] -= 1; e3 = xl * pr / BATCH; e2 = ln2_b((e3 @ W[2]) * gain * df_(r2), r2, q2); e1 = ln_b((e2 @ W1) * df_(r1), r1, q1)
                    if neur and learn is not None: e1 = e1 * learn[a]
                    if neur: W[0][a] -= lrh * (e1.T @ xb) * M[0][a]; W[1][:, a] -= lrh * (e2.T @ k1)
                    else: W[0] -= lrh * (e1.T @ xb) * M[0]; W[1] -= lrh * (e2.T @ k1)
                    B[0][a] -= lrh * e1.sum(0); B[1] -= lrh * e2.sum(0); W[2] -= lro * (e3.T @ k2); B[2] -= lro * e3.sum(0)
                    if live: S['ops'] += 3 * BATCH * (first + len(a) * H2 + 10 * H2)
        if gated: select(raw, y); S['U'] += np.where(S['on'], .01, 1e-4) * (S['on'] - S['U']) if S['t'] > 20 else 0
        if rep: keep_examples(raw, y)
        if wipe: wipe_on_return()
        if live:
            if arm == 'rigl': S['G'] = .9 * S['G'] + .1 * gs[0]
            if moves and S['step'] % 20 == 19: rewire_rigl() if arm == 'rigl' else (grow_for_set() if grow else rewire_neurons(), refit() if fit and sel == 2 and not xdg else 0) if neur else rewire_sel()
        S['step'] += live
        if gated and S['gid'] >= 0 and (S['own'] == S['gid']).any(): S['lastb'] = S['gid']
        if ghost and live and S['gs'][0]:
            g = S['gs']; k_ = np.exp(-1. / ghost); g[0] *= k_; g[1] *= k_; g[2] *= k_
            if g[0] < 1e-3: S['gs'] = [0, 0., 0.]
        if live and npc and S['step'] % 100 == 0: evict()
        return acc

    def participation(h, g, Wo):
        """how much each neuron takes part, one number per neuron and batch. h: outputs, g: loss gradient at the outputs, Wo: outgoing weights
        act forward only, grad backward only, out output side only, cbp forward x output (continual backprop), std spread x output,
        taylor forward x backward (ours), signed the same without squaring each image, all3 low only if low in forward, backward and output"""
        if score == 'act': return h.mean(0)
        if score == 'grad': return np.abs(g).mean(0)
        if score == 'out': return np.abs(Wo).sum(0)
        if score == 'cbp': return h.mean(0) * np.abs(Wo).sum(0)
        if score == 'std': return h.std(0) * np.sqrt((Wo ** 2).sum(0))
        if score == 'signed': return np.abs((h * g).mean(0))
        if score in ('all3', 'any3'):
            v = np.array([x / (x.mean() + 1e-12) for x in (h.mean(0), np.abs(g).mean(0), np.abs(Wo).sum(0))]); return v.max(0) if score == 'all3' else v.min(0)
        return ((h * g) ** 2).mean(0)

    KR = np.random.default_rng([seed, 31])
    def harm(env, n=500):
        """exact knock-out harm of every neuron on fresh images of the environment in use, no selector (wide and dense networks only)"""
        st, lp = env; lin, sp = sets[st]; idx = KR.integers(0, len(X), n); x = KR.normal(0, 1, (n, NIN)).astype(np.float32); x[:, lin] = X[idx][:, sp]; y = lp[Y[idx]]; wk, wp, sh = LIN[st][1:4]
        x[:, wk] = np.sqrt(sh) * ((X[idx][:, wp] - XM[wp]) / XS[wp]) + np.sqrt(1 - sh) * x[:, wk]
        h1 = np.maximum(ln(x @ W[0].T + B[0])[0], 0); r = h1 @ W[1].T + B[1]; h2 = np.maximum(ln(r)[0], 0); o = h2 @ W[2].T + B[2]
        def ce(o): m = o.max(-1, keepdims=True); return (np.log(np.exp(o - m).sum(-1)) + m[..., 0] - o[np.arange(n), y]).mean(-1)
        base = ce(o); a = np.array([ce(np.maximum(ln(r - np.outer(h1[:, i], W[1][:, i]))[0], 0) @ W[2].T + B[2]) for i in range(H)]) - base
        return a, np.array([ce(o - np.outer(h2[:, i], W[2][:, i])) for i in range(H2)]) - base

    def core_of(R, share):
        """R: checks x neurons. For each third of the record (about one stay of an input set) the smallest group of neurons that holds `share`
        of the summed score. The core is every neuron that is in the group of at least one third."""
        core = np.zeros(R.shape[1], bool)
        for T in np.array_split(R, 3):
            v = np.nanmean(T, 0) if len(T) else np.zeros(R.shape[1]); v = np.nan_to_num(np.maximum(v, 0)); o = np.argsort(-v); k = np.searchsorted(np.cumsum(v[o]), share * v.sum()) + 1; core[o[:k]] = True
        return core

    def forget(q, i):
        """neuron i of layer q starts again: no record, and a full cycle of grace"""
        S['u'][q][i] = 0; S['age'][q][i] = 0; S['seen'][q][i] = 0; S['born'][q][i] = S['step']; S['ring'][q][:, i] = np.nan

    def evict():
        """Every 100 steps. An NPC neuron is one that has been of little use in EVERY situation of the last `win` blocks of 100 steps: its best
        block is under tau times the average best block of its group (its own input set in a neuron-choosing network, else its layer).
        A neuron that is idle now but was useful for an earlier set is therefore kept. No neuron is judged before it has lived `win` blocks.
        npc='del'    the neuron is removed for good. In a sparse network its connections are given to the neurons that stay (regrow=1).
        npc='split'  its place goes to a noisy copy of the most useful neuron of its group, which shares its output weights.
        rnd=1        control: as many as its own rule finds, picked at random among the same neurons.
        yoke=1       control: at every moment as many neurons as the paired rule run removed then, picked at random. Same sizes throughout."""
        nonlocal H, H2
        t = S['step'] // 100 - 1; wait = grace or win                # grace: checks a neuron must have lived before it is judged (default: a full cycle)
        for q in range(2):
            u, a = S['u'][q], S['age'][q]; v = np.where(S['seen'][q] >= 50, u / (1 - ub ** np.maximum(a, 1)), np.nan); S['seen'][q][:] = 0
            if score == 'knock': kn = harm(S['env']) if q == 0 else kn; v = kn[q]
            S['ring'][q][t % win] = v / np.nanmean(np.abs(v)) if norm else v
        if slow < 1 and S['step'] >= 100 * win:
            for q in range(2): S['slow'][q] = np.where(core_of(np.roll(S['ring'][q], -(t % win) - 1, 0), core or .8), slow, 1.).astype(np.float32)
        if until and S['step'] > until: return                       # until: no removal after this step
        gone = [np.zeros(0, int), np.zeros(0, int)]
        for q in range(2):
            if not lay >> q & 1: continue
            n = (H, H2)[q]; own = S['own'] if neur and q == 0 else np.zeros(n, int); ring = S['ring'][q]
            c = np.flatnonzero((S['born'][q] <= S['step'] - 100 * wait) & (own >= 0) & (~np.isnan(ring)).any(0)); pk = np.zeros(n); pk[c] = (np.nanmax if agg == 'max' else np.nanmean)(ring[:, c], 0) if len(c) else 0
            safe = core_of(np.roll(ring, -(t % win) - 1, 0), core) if core else np.zeros(n, bool)
            if fake: ks = int(safe.sum()); safe = np.zeros(n, bool); safe[np.argsort(S['lab'][q])[:ks]] = True      # control: a random core of the same size, the same neurons all the way
            if core and S['step'] >= 100 * win: S['coresize'].append((S['step'], q + 1, int(safe.sum()), n))
            if yoke is not None:
                k = min(yoke.get((S['step'], q + 1), 0), len(c) - floor)
                if k > 0:
                    key = rrew.random(n) if score == 'random' or rnd else pk
                    o = c[np.lexsort((key[c], safe[c]))][:k]; S['short'] += int(safe[o].sum())      # outside the core first; the core only if nothing else is left
                    gone[q] = o; S['kills'].append((S['step'], q + 1, k))
                continue
            bad = []
            for g in np.unique(own[c]):
                m = c[own[c] == g]; b = m[pk[m] < tau * pk[m].mean()] if not mass else m[~core_of(np.roll(ring, -(t % win) - 1, 0), mass)[m]]; b = b[np.argsort(pk[b])][:max(0, len(m) - (floor2 if q and floor2 else floor))]; bad += list(b)      # floor2: the second layer never gets smaller than this
            bad = np.array(sorted(bad, key=lambda i: pk[i])[:max(1, int(cap * n))], int)
            if not len(bad): continue
            if rnd: bad = np.concatenate([rrew.choice(c[own[c] == g], k, replace=False) for g, k in zip(*np.unique(own[bad], return_counts=True))])
            if stop and not dense:                                  # stop=1: never fewer places than the budget has connections
                h = [H - len(gone[0]), H2 - len(gone[1])]
                def room(k): h_ = h.copy(); h_[q] -= k; return h_[0] * NIN + h_[0] * h_[1] + 10 * h_[1]
                while len(bad) and room(len(bad)) < budget: bad = bad[:-1]
                if not len(bad): continue
            S['short'] += int(core_of(np.roll(ring, -(t % win) - 1, 0), .8)[bad].sum())      # how many removed neurons were in the 80% core
            gone[q] = bad; S['kills'].append((S['step'], q + 1, len(bad)))
            if npc == 'split':
                for i in bad:
                    m = np.setdiff1d(c[own[c] == own[i]], bad); 
                    if len(m) == 0: continue
                    j = m[pk[m].argmax()]; pk[j] /= 2; w = W[q]; r = np.sqrt((w[j] ** 2).sum() / max(M[q][j].sum(), 1)); M[q][i] = M[q][j]
                    w[i] = (w[j] + sp * r * rrew.normal(0, 1, w.shape[1])) * M[q][i]; B[q][i] = B[q][j]; W[q + 1][:, j] *= .5; W[q + 1][:, i] = W[q + 1][:, j]; forget(q, i); forget(q, j)
        if npc == 'del' and len(gone[0]) + len(gone[1]):
            if len(gone[1]):                                        # vol: which share of the variance in the layer norm the removed neurons had
                z = S['z2']; dv = (z - z.mean(1, keepdims=True)) ** 2; S['vol'].append((S['step'], len(gone[1]), H2, round(float((dv[:, gone[1]].sum(1) / dv.sum(1)).mean()), 3)))
                if ghost: g = S['gs']; S['gs'] = [g[0] + len(gone[1]), g[1] + float(z[:, gone[1]].sum(1).mean()), g[2] + float((z[:, gone[1]] ** 2).sum(1).mean())]
            if neur and not swap: S['lost'][:9] += np.bincount(S['own'][gone[0]], minlength=9)[:9]
            left = S['own'][gone[0]] if neur else None
            keep = [np.setdiff1d(np.arange(n), g) for n, g in zip((H, H2), gone)]
            for Q in (W, M): Q[0] = Q[0][keep[0]]; Q[1] = np.ascontiguousarray(Q[1][np.ix_(keep[1], keep[0])]); Q[2] = np.ascontiguousarray(Q[2][:, keep[1]])
            S['HW'] = [w[:, keep[1]] for w in S['HW']]                # contiguous, because spread() writes through ravel()
            if S['draft'] is not None: d = S['draft']; S['draft'] = [d[0][keep[0]], d[1][keep[0]], d[2][np.ix_(keep[1], keep[0])], d[3][keep[0]], d[4][keep[0]]]
            if S['fire'] is not None: S['fire'] = S['fire'][keep[1]]
            for q in range(2):
                B[q] = B[q][keep[q]]; S['ring'][q] = S['ring'][q][:, keep[q]]
                for k_ in ('u', 'age', 'seen', 'born', 'ident', 'slow', 'lab'): S[k_][q] = S[k_][q][keep[q]]
            S['own'] = S['own'][keep[0]]; S['G'] = S['G'][keep[0]]; H, H2 = len(keep[0]), len(keep[1]); SH[:] = [(H, NIN), (H2, H), (10, H2)]
            if not dense and not neur and regrow: spread()
            NE[:] = [int(m.sum()) for m in M]
            if swap:                                                # swap=1: every removed neuron is replaced at once by a new one with fresh weights and no outgoing weight yet, so the size never changes
                if neur:
                    for b in np.unique(left): add(0, int((left == b).sum()), int(b), S['groups'][b])
                elif len(gone[0]): add(0, len(gone[0]))
                if len(gone[1]): add(1, len(gone[1]))

    def spread():
        """the connections of removed neurons go to the neurons that stay, so that every layer has the same share filled and the budget is kept.
        First layer: where the gradient is largest. Other layers: at random. New connections start at zero."""
        poss = [a * b for a, b in SH]; full = min(1., budget / sum(poss)); left = budget - sum(int(m.sum()) for m in M)
        for l in range(3):
            k = min(int(poss[l] * full) - int(M[l].sum()), left)
            if k <= 0: continue
            off = np.flatnonzero(~M[l].ravel()); new = off[np.argpartition(-np.abs(S['G'].ravel()[off]), k - 1)[:k]] if l == 0 else rrew.choice(off, k, replace=False)
            M[l].ravel()[new] = True; W[l].ravel()[new] = 0; left -= k; S['moved'] += k

    CR = np.random.default_rng([seed, 21]); CEN = []
    def take_census(env):
        """remove each live first-layer neuron alone, on 1,000 fresh images of the environment in use; nothing is trained"""
        st, lp = env; lin, sp = sets[st]; n = 1000; idx = CR.integers(0, len(X), n); x = CR.normal(0, 1, (n, NIN)).astype(np.float32); x[:, lin] = X[idx][:, sp]; y = lp[Y[idx]]
        wk, wp, sh = LIN[st][1:4]
        if len(wk): x[:, wk] = np.sqrt(sh) * ((X[idx][:, wp] - XM[wp]) / XS[wp]) + np.sqrt(1 - sh) * x[:, wk]
        if gated: x = x * S['on']
        A = np.arange(H)
        if neur:
            li = (M[0] & S['on']).any(1); own, cur = S['own'], current()[0]
            if borrow and not (cur >= 0 and (own == cur).sum() + S['lost'][cur] >= .8 * share_of(max(len(S['gn']), 1))): return
            mine = (own == cur) if borrow else (own < 0) | (own == cur); A = np.flatnonzero(li & mine)
            if len(A) == 0: return
        h1 = np.maximum(ln(x @ W[0][A].T + B[0][A])[0], 0); Wo = W[1][:, A]; r2 = h1 @ Wo.T + B[1]
        def ce(r):
            o = np.maximum(ln(r)[0], 0) @ W[2].T + B[2]; o = o - o.max(1, keepdims=True); return float((np.log(np.exp(o).sum(1)) - o[np.arange(n), y]).mean()), float((o.argmax(1) == y).mean())
        base = ce(r2); d = np.array([ce(r2 - np.outer(h1[:, i], Wo[:, i])) for i in range(len(A))]) - base
        fair = d[:, 0].mean(); bad = d[:, 0] < .1 * fair; g = ce(r2 - h1[:, bad] @ Wo[:, bad].T); q = CR.choice(len(A), int(bad.sum()), replace=False); gr = ce(r2 - h1[:, q] @ Wo[:, q].T)
        h2 = np.maximum(ln(r2)[0], 0); o = h2 @ W[2].T + B[2]
        def ce2(o): o = o - o.max(1, keepdims=True); return float((np.log(np.exp(o).sum(1)) - o[np.arange(n), y]).mean())
        d2 = np.array([ce2(o - np.outer(h2[:, i], W[2][:, i])) for i in range(H2)]) - base[0]
        CEN.append(dict(st=st, loss=base[0], acc=base[1], all_npc_acc=g[1] - base[1], rand_acc=gr[1] - base[1], id1=S['ident'][0][A].tolist(), d1=np.round(d[:, 0], 6).tolist(), id2=S['ident'][1].tolist(), d2=np.round(d2, 6).tolist()))

    # decoy lines: each line shows one of the 100 most variable pixels of an unrelated image
    dec = np.random.default_rng([seed, 7]).choice(np.argsort(-X.var(0))[:100], NIN)
    t0 = time.time(); wmax = 0; accs, share, hit, false_on, weak_on, gids = [], [], [], [], [], []
    for e in order:
        switch(envs[e][0]); accs.append([step(envs[e], rdata) for _ in range(SEG)])
        Hlog.append((H, H2)); OPS.append(S['ops']); wmax = max(wmax, sum(int(m.sum()) for m in M))
        if census and len(accs) > 60: take_census(envs[e])
        share.append([float(M[0][:, s[0]].sum() / M[0].sum()) for s in sets])
        if gated: lin = LIN[envs[e][0]][0]; wk = LIN[envs[e][0]][1]; weak_on.append(float(S['on'][wk].mean()) if len(wk) else 0.); gids.append(int(S['gid'])); hit.append(float(S['on'][lin].mean())); false_on.append(int(S['on'].sum() - S['on'][lin].sum() - S['on'][wk].sum()))
    snap = [[a.copy() for a in Q] for Q in (W, M, B)]; cp = lambda v: [a.copy() if hasattr(a, 'copy') else a for a in v] if isinstance(v, list) else v.copy() if hasattr(v, 'copy') else v; keepS = {k: cp(v) for k, v in S.items()}
    fresh = ini(0, np.random.default_rng([seed, 8])); probe = {}
    for kind in () if quick else ('full', 'wiring'):              # quick=1: skip the memory checks after the stream, which change nothing else
        for lab, st in (('old', 0), ('new', 3)):
            for Q, s in zip((W, M, B), snap): Q[:] = [a.copy() for a in s]
            S.update({k: cp(v) for k, v in keepS.items()})
            if arm == 'matched': S['cur'] = None
            rng = np.random.default_rng([seed, 9]); switch(st)
            if kind == 'wiring': W[0] = fresh * M[0]
            probe[f'{kind}_{lab}'] = [float(np.mean([step((st, lp), rng, live=False) for _ in range(SEG)])) for lp in plab]
    # after the stream: a fourth, never-seen set for 1,000 steps with everything live, then the first set again for 500 steps
    for Q, s_ in zip((W, M, B), snap): Q[:] = [a.copy() for a in s_]
    S.update({k: cp(v) for k, v in keepS.items()}); extra = {}
    if arm not in ('matched', 'oracle_keep', 'dense_oracle'):
        extra['new'] = [round(100 * np.mean([step((3, lp), rdata) for _ in range(SEG)]), 3) for lp in plab * 2]
        extra['first_again'] = [round(100 * np.mean([step((0, lp), rdata) for _ in range(SEG)]), 3) for lp in plab]
    HP = {}
    if hprobe:                                                      # memory check: from the finished network, 300 steps on every input set with both hidden layers frozen; sets 0-2 are old, set 3 was never seen
        for st in range(4):
            for hq in range(hprobe):
                for Q, s_ in zip((W, M, B), snap): Q[:] = [a.copy() for a in s_]
                S.update({k: cp(v) for k, v in keepS.items()}); H, H2 = len(W[0]), len(W[1]); SH[:] = [(H, NIN), (H2, H), (10, H2)]; NE[:] = [int(m.sum()) for m in M]
                S['frozen'] = True; rng = np.random.default_rng([seed, 31, st, hq]); switch(st)
                HP.setdefault(str(st), []).append([float(np.mean([step((st, lp), rng) for _ in range(SEG)])) for lp in [rng.permutation(10) for _ in range(3)]])
                S['frozen'] = False
    assert npc or grow or [int(m.sum()) for m in snap[1]] == NE == [int(m.sum()) for m in M]
    assert dense or grow or swap or wmax <= budget + 2, wmax             # each layer is rounded by itself
    if npc == 'del' and arm == 'rigl' and regrow: assert abs(sum(int(m.sum()) for m in M) - min(budget, sum(a * b for a, b in SH))) <= 3
    end_w = [int(m.sum()) for m in snap[1]]
    return dict(floor2=floor2, xg=xg, reps=reps, xup=xup, xk=xk, xc=xc, xu=xu, xf=xf, xl=xl, heads=heads, hlog=keepS['hlog'], nheads=len(keepS['HW']), pre=pre, wake=wake, inh=inh, quick=quick, ghn=ghn, gnt=gnt, hsn=hsn, dinit=dinit, rep=rep, rn=rn, rk=rk, rw=rw, rc=rc, reads=[float(snap[1][0][keepS['own'] == c].sum(1).mean()) if (keepS['own'] == c).any() else 0. for c in range(3)], hs=hs, gstep=gstep, ghid=ghid, gfast=gfast, gslow=gslow, act=act, ph=ph, hprobe=HP, shared=shr, draft=draft, ghost=ghost, gain=gain, mask=mask, vol=S['vol'], last=[int(envs[e][0]) for e in order[-1:]], ops=OPS, adds=[list(map(int, a)) for a in keepS['adds']], grow=grow, gh=gh, keepin=keepin, cycles=cycles, grace=grace, until=until, swap=swap, copy=copy, fill=fill, arm=arm, H=[H0, H20], Hend=[len(snap[0][0]), len(snap[0][1])], ident=[v.tolist() for v in keepS['ident']], end_w=sum(end_w), wmax=wmax, Hlog=Hlog, sp=sp, reserve=reserve, owners=np.bincount(keepS['own'] + 1).tolist(), lr=lr, seed=seed, beta=beta, th=th, frac=frac, init=init, decoy=decoy, budget=budget, recall=recall, bfast=bfast, tg=tg, ngroups=len(keepS['groups']), gsize=keepS['groups'].sum(1).tolist(), weights=sum(NE), moved=S['moved'],
                secs=time.time() - t0, order=order, accs=[[round(a * 16) for a in s] for s in accs], share=share, hit=hit, false_on=false_on, weak_on=weak_on, gids=gids, stream=stream, sel=sel, th2=th2, rel=rel, mar=mar, pw=pw, og=og, owk=owk, fit=fit, borrow=borrow, ns=ns, nw=nw, lo=lo, hi=hi, probe=probe, extra=extra, wipe=wipe, npc=npc, tau=tau, rnd=rnd, lay=lay, win=win, cap=cap, regrow=regrow, stop=stop, yoked=yoke is not None, score=score, agg=agg, norm=norm, core=core, mass=mass, slow=slow, short=S['short'], kills=S['kills'], coresize=S['coresize'], fake=fake, cw=cw, census=CEN)

if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for job in sys.argv[2:]:
        p = f'{out}/{job.replace(":", "_")}.json'
        if len(p) - len(out) > 230: import hashlib; q_ = job.split(':'); p = f'{out}/{q_[0]}_{q_[1]}_{q_[3]}_{hashlib.md5(job.encode()).hexdigest()[:10]}.json'      # a file name may have 255 letters
        if os.path.exists(p): continue
        a, H, lr, seed, *kv = job.split(':'); kv = dict(x.split('=') for x in kv)
        kw = {k: (v if k in ('init', 'stream', 'npc', 'score', 'agg', 'act') else int(v) if k in ('decoy', 'budget', 'recall', 'wipe', 'sel', 'og', 'fit', 'borrow', 'owk', 'ns', 'nw', 'rnd', 'lay', 'win', 'regrow', 'stop', 'yoke', 'norm', 'census', 'floor', 'fake', 'grow', 'gh', 'keepin', 'cycles', 'grace', 'until', 'swap', 'copy', 'fill', 'hprobe', 'shr', 'draft', 'ghost', 'mask', 'rep', 'rn', 'rk', 'quick', 'gnt', 'inh', 'wake', 'pre', 'heads', 'hw', 'floor2', 'reps', 'xg', 'xup', 'xk', 'xu', 'xf') else float(v)) for k, v in kv.items()}
        if kw.pop('yoke', 0):                                       # the paired run of the rule, same seed: how many neurons it removed at each check
            q = os.path.join(os.environ['YOKE'], os.path.basename(p).split('_npc=del')[0] + '_npc=del_tau=.1.json')
            kw['yoke'] = {(k[0], k[1]): k[2] for k in json.load(open(q))['kills']}
        r = run(a, tuple(map(int, H.split('x'))) if 'x' in H else int(H), float(lr), int(seed), **kw); json.dump(r, open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)
