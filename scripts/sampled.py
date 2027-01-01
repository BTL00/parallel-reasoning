"""Intent: exit rule for engines without probabilities: probes are SAMPLED at temperature 1, stop when the last k draws agree. Simulated from recorded probabilities.
Usage: sampled.py <bank> <problems>...   Constraints: offline, tuning banks only; a draw gives the recorded greedy answer with its probability, otherwise something unique (so agreement on a wrong draw is slightly underestimated).
Boundary conditions: chains without exit run to their end; the time of the probes is not counted here."""
import random, statistics as st, sys
A = sys.argv[1:]; sys.argv = sys.argv[:1]
from grade import same
from replay import PROBE_LATENCY, load
F = 350
def exit_at(c, k, m, d, rng):
    """Intent: (tokens, answer) of the rule: up to d draws at every m-th probe (the first at m x 128 tokens), the first unequal one ends the point, k equal draws in a row. Constraints: past only. Boundary conditions: no exit gives the end."""
    a, run = None, 0
    for i, (n, x, q, end) in enumerate(c):
        if end: return n, x
        if (i + 1) % m: continue
        for _ in range(d):
            y = x if x and rng.random() < q else object()
            eq = y == a; run = run + 1 if eq else 1; a = y
            if not eq or run >= k: break
        if run >= k: return n + PROBE_LATENCY, a
    return c[-1][0], c[-1][1]
for bank, prob in zip(A[::2], A[1::2]):
    ok, gold, _ = load(bank, prob); ids = sorted(ok); print(bank); B = [random.Random(z).choices(ids, k=len(ids)) for z in range(1000)]
    for m, d, k in ((2, 2, 3), (2, 2, 4), (2, 2, 5), (2, 2, 6), (2, 2, 7), (2, 3, 4), (2, 3, 5), (2, 3, 6), (2, 3, 7), (2, 4, 5), (2, 4, 7), (3, 3, 5), (2, 2, 8), (2, 2, 10), (2, 2, 12), (2, 3, 10), (2, 4, 12), (2, 4, 16)):
        rng = random.Random(1); r = {i: [(exit_at(c, k, m, d, rng), c[-1]) for c in ok[i] for _ in range(20)] for i in ids}
        t = st.mean(st.mean(x[0][0] + F for x in r[i]) for i in ids); b = st.mean(st.mean(x[1][0] + F for x in r[i]) for i in ids)
        g = {i: st.mean(same(x[0][1], gold[i]) - same(x[1][1], gold[i]) for x in r[i]) for i in ids}; q = sorted(st.mean(g[i] for i in z) for z in B)
        print(f'every {128*m}, {d} draws, {k} equal: {b/t:.2f}x accuracy {100*st.mean(g.values()):+.1f} [{100*q[25]:+.1f}, {100*q[974]:+.1f}]')
