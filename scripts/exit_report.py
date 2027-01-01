"""Intent: what the sure stop does on recorded chains, each chain against itself: tokens and accuracy with the stop and without it. This removes the chance differences in length that a live test has.
Usage: exit_report.py <bank.jsonl> <questions.jsonl> [final text tokens]
Constraints: offline; the rule is the one of the live tests (stable 2, p 0.9, every probe) next to neighbours; the cost of a probe is the latency of one probe, the drafter is not modelled; intervals are a bootstrap over questions.
Boundary conditions: a cut-off last line and chains without an end are skipped; a question that was recorded again after a stop counts once, with its last recording; an empty answer is wrong; a chain that is never sure keeps its own end."""
import collections, json, random, statistics as st, sys
from grade import same
from replay import PROBE_LATENCY, norm
bank, src, F = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 100
Q = {j['id']: j for j in map(json.loads, open(src, encoding='utf8'))}; C = collections.defaultdict(list)
for l in open(bank, encoding='utf8'):
    if not l.endswith('}\n'): continue
    j = json.loads(l)
    if j['type'] in ('probe', 'end'):
        c = C[j['id'], j['chain']]
        if c and (c[-1][1] or j['n'] < c[-1][0]): c.clear()  # the question was run again after a stop
        c.append((j['n'], j['type'] == 'end', norm(j['answer']), j['p']))
C = {k: sorted(v) for k, v in C.items() if any(e for _, e, _, _ in v)}

def stop(c, stable, p_min):
    """Intent: (tokens, answer) with the rule. Constraints: past events only. Boundary conditions: the end of the chain counts as its own answer."""
    last, run = None, 0
    for n, end, a, p in c:
        if end: return n, a
        run = run + 1 if a and a == last else int(bool(a)); last = a
        if run >= stable and p >= p_min: return n + PROBE_LATENCY, a
    return c[-1][0], c[-1][2]

by = collections.defaultdict(list)
for (i, _), c in C.items(): by[i].append(c)
print(f'{len(by)} questions, {len(C)} chains, final text {F} tokens; mean thinking {st.mean(c[-1][0] for c in C.values()):.0f}, median {st.median(c[-1][0] for c in C.values()):.0f}')
for stable, p_min in ((2, .9), (2, .8), (3, .9), (2, .95), (3, .95), (4, .9), (2, .99), (3, .99), (4, .95), (6, .95), (8, .95), (4, .99), (6, .99)):
    R = {i: [(stop(c, stable, p_min), next((n, a) for n, e, a, _ in c if e)) for c in cs] for i, cs in by.items()}
    T = {i: (st.mean(x[1][0] + F for x in r), st.mean(min(x[0][0], x[1][0]) + F for x in r), 100 * st.mean(same(x[1][1], Q[i]['answer']) for x in r), 100 * st.mean(same(x[0][1], Q[i]['answer']) for x in r)) for i, r in R.items()}
    sp = lambda ids: sum(T[i][0] for i in ids) / sum(T[i][1] for i in ids); ac = lambda ids: st.mean(T[i][3] - T[i][2] for i in ids)
    ids = sorted(T); rnd = random.Random(0); B = [rnd.choices(ids, k=len(ids)) for _ in range(4000)]; s = sorted(map(sp, B)); a = sorted(map(ac, B))
    print(f'stable {stable} p {p_min}: speed {sp(ids):.2f}x [{s[100]:.2f}, {s[3899]:.2f}], accuracy {st.mean(T[i][2] for i in ids):.1f} -> {st.mean(T[i][3] for i in ids):.1f}, {ac(ids):+.1f} [{a[100]:+.1f}, {a[3899]:+.1f}]')
