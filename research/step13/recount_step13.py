"""Second count of Step 13 in plain Python: no numpy, no code shared with analyze_step13.py. python3 recount_step13.py DIGITS_DIR CLOTHING_DIR"""
import json, math, os, sys
mean = lambda x: sum(x) / len(x)
def load(D):
    R = {}
    for n in sorted(os.listdir(D)):
        for f in sorted(os.listdir(os.path.join(D, n))):
            with open(os.path.join(D, n, f)) as h: r = json.load(h)
            R[n, r['seed']] = [sum(x) / 1600 * 100 for x in r['accs']], mean(r['extra']['new']), r['ops'][-1]
    return R
M = {'whole': lambda r: mean(r[0]), 'first3k': lambda r: mean(r[0][:30]), 'late': lambda r: mean(r[0][240:]), 'return': lambda r: mean([r[0][i] for i in range(240, 360, 10)]), 'never': lambda r: r[1]}
for name, D in (('digits', sys.argv[1]), ('clothing', sys.argv[2])):
    R = load(D); assert len(R) == 84; print('=====', name)
    for a, b in (('small', 'r34x46'), ('small', 'r28x67'), ('large', 'r80x100'), ('large', 'r100x70'), ('small', 'small_nofill')):
        o = []
        for k, g in M.items():
            d = [g(R[a, s]) - g(R[b, s]) for s in range(1024, 1036)]; m = mean(d); h = 2.201 * math.sqrt(sum((x - m) ** 2 for x in d) / 11 / 12); o.append(f'{k} {m:+.2f} [{m - h:+.2f}, {m + h:+.2f}]')
        print(a, '-', b, '|', ' | '.join(o), '| cost %.3f' % (mean([R[a, s][2] for s in range(1024, 1036)]) / mean([R[b, s][2] for s in range(1024, 1036)])))
