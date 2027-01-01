"""Intent: the control for early stopping: one chain with a fixed, smaller thinking limit, on the same recorded chains as the quorum rules.
Constraints: the answer at limit B is what the probe at B said, or the final answer if the chain ended before; replay only, single-chain speed.
Boundary conditions: a chain without a probe at B uses its last probe before B; an empty answer counts as wrong.
Usage: budget.py <bank> <problems>
"""
import random, statistics as st, sys
from grade import same
from replay import load, quorum, race, speed_curve
sec = speed_curve({1: 58, 4: 198, 8: 337, 16: 496}); ok, gold, n = load(sys.argv[1], sys.argv[2]); ids = sorted(ok)
B = [random.Random(z).choices(ids, k=len(ids)) for z in range(4000)]

def at(chain, limit):
    """Intent: (tokens, answer) of one chain cut at limit. Constraints: events are ordered by tokens. Boundary conditions: no event before the limit gives an empty answer."""
    if chain[-1][0] <= limit: return chain[-1][0], chain[-1][1]
    past = [e for e in chain if e[0] <= limit]
    return limit, past[-1][1] if past else ''

def rule(k, a):
    """Intent: mean time and accuracy per problem of a quorum rule. Constraints: stable 2, p_min 0.8. Boundary conditions: k above the recorded chains raises."""
    o = {}
    for i in ids:
        rnd = random.Random(f'{i}{k}'); q = [race(rnd.sample(ok[i], k), quorum(a, 2, .8), sec) for _ in range(60)]
        o[i] = st.mean(x[0] for x in q), st.mean(same(x[1], gold[i]) for x in q)
    return o

two = rule(2, 2); t2 = st.mean(v[0] for v in two.values())
print(f'2 chains, agree 2: {t2:.0f} s, {100*st.mean(v[1] for v in two.values()):.1f}%')
top = max(c[-1][0] for i in ids for c in ok[i])
for limit in sorted({round(top * f / 256) * 256 for f in (.25, .375, .5, .625, .75, .875, 1)} | {round(t2 / sec(1) / 256) * 256}):
    x = {i: [at(c, limit) for c in ok[i]] for i in ids}
    acc = {i: st.mean(same(a, gold[i]) for _, a in x[i]) for i in ids}
    d = sorted(st.mean(two[i][1] - acc[i] for i in b) for b in B)
    print(f'limit {limit:6d}: {st.mean(t for i in ids for t, _ in x[i]) * sec(1):4.0f} s, {100*st.mean(acc.values()):.1f}%  | 2-chain quorum is {100*st.mean(two[i][1]-acc[i] for i in ids):+.1f} points [{100*d[100]:+.1f}, {100*d[3899]:+.1f}]')
