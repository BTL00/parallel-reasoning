"""Intent: compare count-based quorum with confidence-weighted voting under repeated half splits: choose on one half, report on the other.
Constraints: replay only; a rule is chosen as the fastest one that loses no accuracy against the sequential baseline on the tuning half. Boundary conditions: if none qualifies, the most accurate rule is taken.
Usage: weighted.py <bank> <problems> [more bank problems pairs]
"""
import itertools, random, statistics as st, sys
from collections import defaultdict
from grade import same
from replay import load, quorum, race, speed_curve
sec = speed_curve({1: 58, 4: 198, 8: 337, 16: 496}); ok, gold = {}, {}
for b, d in zip(sys.argv[1::2], sys.argv[2::2]):
    o, g, _ = load(b, d); ok.update(o); gold.update(g)

def weighted(theta, stable, power, against):
    """Intent: stop when the leading answer has enough confidence mass. Constraints: finished chains weigh 1; others p^power after `stable` equal probes. Boundary conditions: rival mass is subtracted times `against`."""
    def f(state):
        w = defaultdict(float)
        for x in state:
            if x['a']: w[x['a']] += 1.0 if x['e'] else x['p'] ** power if x['s'] >= stable else 0.0
        if not w: return None
        a = max(w, key=w.get); return a if w[a] - against * (sum(w.values()) - w[a]) >= theta else None
    return f

rules = {('count', a, s, p): quorum(a, s, p) for a in (1, 2, 3, 4) for s in (1, 2, 3) for p in (0.6, 0.8, 0.9, 0.95)}
rules.update({('weighted', t, s, g, l): weighted(t, s, g, l) for t in (0.9, 0.97, 1.3, 1.6, 1.9, 2.3, 2.7) for s in (1, 2, 3) for g in (2, 6) for l in (0.0, 0.5)})
ids = sorted(ok); base_t = {i: st.mean(c[-1][0] for c in ok[i]) * sec(1) for i in ids}; base_a = {i: st.mean(same(c[-1][1], gold[i]) for c in ok[i]) for i in ids}
print(len(ids), 'problems, sequential accuracy', round(100 * st.mean(base_a.values()), 1))
for k in (1, 2, 4):
    res = {}
    for name, r in rules.items():
        if name[0] == 'count' and name[1] > k: continue
        out = {}
        for i in ids:
            rnd = random.Random(f'{i}{k}'); q = [race(rnd.sample(ok[i], k), r, sec) for _ in range(8)]
            out[i] = (st.mean(x[0] for x in q), st.mean(same(x[1], gold[i]) for x in q))
        res[name] = out
    for kind in ('count', 'weighted'):
        fam = {n: o for n, o in res.items() if n[0] == kind}; sp, da, pick = [], [], defaultdict(int)
        for z in range(200):
            h = ids[:]; random.Random(z).shuffle(h); a, b = h[::2], h[1::2]
            sc = lambda n, s: (sum(base_t[i] for i in s) / sum(fam[n][i][0] for i in s), st.mean(fam[n][i][1] - base_a[i] for i in s))
            good = [n for n in fam if sc(n, a)[1] >= 0]; n = max(good, key=lambda n: sc(n, a)[0]) if good else max(fam, key=lambda n: sc(n, a)[1])
            s, d = sc(n, b); sp.append(s); da.append(d); pick[n] += 1
        q = lambda v, f: sorted(v)[int(f * len(v))]
        print(f'K={k} {kind:8s} held-out {st.mean(sp):.2f}x [{q(sp,.05):.2f},{q(sp,.95):.2f}]  {100*st.mean(da):+.1f}pp [{100*q(da,.05):+.1f},{100*q(da,.95):+.1f}]  most chosen {max(pick, key=pick.get)} ({max(pick.values())}/200)', flush=True)
