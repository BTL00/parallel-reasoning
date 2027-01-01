"""Intent: speedup and accuracy of fixed stop rules against one sequential chain, with paired bootstrap intervals over problems.
Constraints: the rules are fixed here (server defaults and neighbours), nothing is tuned; replay only. Boundary conditions: widths above the recorded number of chains are skipped.
Usage: ci.py <bank> <problems> [title]
"""
import random, statistics as st, sys
from grade import same
from replay import load, quorum, race, speed_curve
sec = speed_curve({1: 58, 4: 198, 8: 337, 16: 496}); ok, gold, n = load(sys.argv[1], sys.argv[2]); ids = sorted(ok)
bt = {i: st.mean(c[-1][0] for c in ok[i]) * sec(1) for i in ids}; ba = {i: st.mean(same(c[-1][1], gold[i]) for c in ok[i]) for i in ids}
print(f"{len(ids)} problems, {n} chains each; sequential {st.mean(bt.values()):.0f} s, accuracy {100*st.mean(ba.values()):.1f}%")
for label, k, r in (('1 chain, early exit', 1, quorum(1, 2, .8)), ('2 chains, agree 2', 2, quorum(2, 2, .8)), ('4 chains, agree 2', 4, quorum(2, 2, .8)), ('4 chains, agree 3', 4, quorum(3, 2, .8)), ('4 chains, agree 2, no p_min', 4, quorum(2, 2, 0.0))):
    if k > n: continue
    o = {}
    for i in ids:
        rnd = random.Random(f'{i}{k}'); q = [race(rnd.sample(ok[i], k), r, sec) for _ in range(60)]
        o[i] = (st.mean(x[0] for x in q), st.mean(same(x[1], gold[i]) for x in q), st.mean(x[2] for x in q))
    B = [random.Random(z).choices(ids, k=len(ids)) for z in range(4000)]
    s = sorted(sum(bt[i] for i in b) / sum(o[i][0] for i in b) for b in B); d = sorted(st.mean(o[i][1] - ba[i] for i in b) for b in B)
    print(f"| {label} | {st.mean(v[0] for v in o.values()):.0f} s | {sum(bt.values())/sum(v[0] for v in o.values()):.2f}x [{s[100]:.2f}, {s[3899]:.2f}] | {100*st.mean(v[1] for v in o.values()):.1f}% | {100*st.mean(o[i][1]-ba[i] for i in ids):+.1f} [{100*d[100]:+.1f}, {100*d[3899]:+.1f}] | {st.mean(v[2] for v in o.values()):.0f} |")
