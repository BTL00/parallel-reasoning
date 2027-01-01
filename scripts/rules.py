"""Intent: compare three families of early stop rules on recorded chains at a similar saving: agreement of greedy probes alone, probability with agreement, and equal sampled draws.
  Answers the question of arXiv 2609.09989 (is agreement alone a safe signal?) for our recordings.
Usage: rules.py <bank.jsonl> <questions.jsonl> [<bank> <questions> ...]
Constraints: offline; every chain is compared with its own end; a draw gives the recorded greedy answer with its probability, otherwise something unique (agreement on a wrong draw is slightly underestimated); 20 simulated runs per chain
  for the sampled rules; 350 tokens of final text; intervals are a bootstrap over questions. Boundary conditions: a chain that never fires keeps its end and does not count as a stop; "changed" = the answer at the stop differs from the chain's final answer;
  an unfinished final answer (empty) counts as changed only if the stop had an answer."""
import random, statistics as st, sys
from grade import same
from replay import PROBE_LATENCY, load
F = 350

def agreement(c, k, p_min, rng):
    """Intent: (tokens, answer, stopped) when k consecutive greedy probes agree and the newest has probability p_min. Constraints: p_min 0 is agreement alone; past only. Boundary conditions: empty answers never agree."""
    last, run = None, 0
    for n, a, p, end in c:
        if end: return n, a, False
        run = run + 1 if a and a == last else int(bool(a)); last = a
        if run >= k and p >= p_min: return n + PROBE_LATENCY, a, True
    return c[-1][0], c[-1][1], False

def draws(c, k, d, rng):
    """Intent: the same for k equal draws in a row, at most d at every second probe, so at 256, 512, ... tokens like the client and Strata. Constraints: past only, probes recorded every 128 tokens from 128 on. Boundary conditions: the first unequal draw ends the point."""
    last, run = None, 0
    for i, (n, a, p, end) in enumerate(c):
        if end: return n, a, False
        if (i + 1) % 2: continue
        for _ in range(d):
            y = a if a and rng.random() < p else object(); eq = y == last; run = run + 1 if eq else 1; last = y
            if not eq or run >= k: break
        if run >= k: return n + PROBE_LATENCY, last, True
    return c[-1][0], c[-1][1], False

RULES = [(f'agreement only, {k} probes', agreement, (k, 0.0), 1) for k in (3, 4, 6, 8, 12, 16, 24)] + \
        [(f'p {p}, {k} probes', agreement, (k, p), 1) for p, k in ((.9, 2), (.95, 3), (.99, 1), (.99, 3), (.99, 6))] + [(f'{k} equal draws', draws, (k, 2), 20) for k in (5, 7, 10, 12)]
A = sys.argv[1:]
for bank, src in zip(A[::2], A[1::2]):
    ok, gold, _ = load(bank, src); ids = sorted(ok); B = [random.Random(z).choices(ids, k=len(ids)) for z in range(2000)]
    print(f'\n{bank}: {len(ids)} questions, chain itself {100 * st.mean(same(c[-1][1], gold[i]) for i in ids for c in ok[i]):.1f}% correct\n| Rule | Speed | Change in points | Stops | Stop on an answer that the chain changes later | of these: right answer lost / wrong answer avoided |\n|---|---|---|---|---|---|')
    for name, f, args, reps in RULES:
        rng = random.Random(1); R = {}
        for i in ids:
            r = [(f(c, *args, rng), c[-1]) for c in ok[i] for _ in range(reps)]; e = 1 / len(r)
            good = [(same(x[1], gold[i]), same(z[1], gold[i])) for x, z in r]; ch = [x[2] and not (x[1] == z[1] or same(x[1], z[1])) for x, z in r]
            R[i] = (sum(z[0] + F for _, z in r) * e, sum(min(x[0], z[0]) + F for x, z in r) * e, 100 * sum(a - b for a, b in good) * e, sum(x[2] for x, _ in r) * e, sum(ch) * e, sum(h and b and not a for h, (a, b) in zip(ch, good)) * e, sum(h and a and not b for h, (a, b) in zip(ch, good)) * e)
        q = lambda g: [g(b) for b in (ids, *B)]; ci = lambda v: (v[0], sorted(v[1:])[50], sorted(v[1:])[1949]); S = lambda b, k: sum(R[i][k] for i in b)
        sp = ci(q(lambda b: S(b, 0) / S(b, 1))); ac = ci(q(lambda b: S(b, 2) / len(b))); cg = ci(q(lambda b: 100 * S(b, 4) / max(S(b, 3), 1e-9)))
        print(f'| {name} | {sp[0]:.2f}x [{sp[1]:.2f}, {sp[2]:.2f}] | {ac[0]:+.1f} [{ac[1]:+.1f}, {ac[2]:+.1f}] | {100 * S(ids, 3) / len(ids):.0f}% | {cg[0]:.1f}% [{cg[1]:.1f}, {cg[2]:.1f}] | {100 * S(ids, 5) / len(ids):.1f}% / {100 * S(ids, 6) / len(ids):.1f}% |')
