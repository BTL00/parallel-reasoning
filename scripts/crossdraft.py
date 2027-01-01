"""Intent: how many tokens per step would chains of one problem gain if they drafted from each other's text (n-gram lookup), against drafting from their own text only?
Constraints: replay of recorded sampled chains, so a draft token counts as accepted exactly when the chain really produced it (what lossless verification does);
  a chain sees only tokens that exist at that step. The tokenizer is Qwen3's, near but not identical to the model's. Step cost comes from the measured batch curve.
Boundary conditions: no match means no draft and one token per step; finished chains stay in the corpus.
"""
import collections, json, statistics as st, sys
from tokenizers import Tokenizer
bank, tok_path, limit = sys.argv[1], sys.argv[2], int(sys.argv[3])
tok = Tokenizer.from_file(tok_path); ch = collections.defaultdict(dict)
for l in open(bank, encoding='utf8'):
    try: j = json.loads(l)
    except ValueError: continue
    if j['type'] == 'end': ch[j['id']][j['chain']] = tok.encode(j['text'], add_special_tokens=False).ids[:6000]

COST = lambda n: 0.0163 + 0.00095 * n  # seconds for a step that decodes n tokens (fit of 1, 4, 8, 16 streams)

def simulate(chains, share, n_min, d_max):
    """Intent: replay all chains in lockstep. Constraints: one index per corpus, latest match wins. Boundary conditions: chains shorter than n_min never draft early."""
    k = len(chains); pos = [0] * k; idx = [dict() for _ in range(1 if share else k)]; t = 0.0; steps = drafted = accepted = 0
    first = [None] * k
    while any(p < len(c) for p, c in zip(pos, chains)):
        batch = 0; new = []
        for i, c in enumerate(chains):
            p = pos[i]
            if p >= len(c): continue
            d = []
            if p >= n_min:
                hit = idx[0 if share else i].get(tuple(c[p - n_min:p]))
                if hit: s, q = hit; d = chains[s][q:min(q + d_max, pos[s])]
            a = 0
            while a < len(d) and p + a < len(c) and d[a] == c[p + a]: a += 1
            batch += 1 + len(d); drafted += len(d); accepted += a; new.append((i, min(len(c), p + a + 1)))
        for i, q in new:
            for e in range(max(pos[i], n_min), q): idx[0 if share else i][tuple(chains[i][e - n_min:e])] = (i, e)
            pos[i] = q
        t += COST(batch); steps += 1
        for i, q in new:
            if q >= len(chains[i]) and first[i] is None: first[i] = t
    return t, steps, sum(map(len, chains)), drafted, accepted

rows = [[c for _, c in sorted(v.items())] for v in list(ch.values())[:limit]]
print(len(rows), 'problems, mean chain length', round(st.mean(len(c) for r in rows for c in r)))
for k in (1, 4, 8):
    base = sum(simulate(r[:k], False, 4, 0)[0] for r in rows)
    for share in ((False,) if k == 1 else (False, True)):
        for n_min, d in ((3, 4), (4, 8), (6, 8), (8, 16)):
            s = [simulate(r[:k], share, n_min, d) for r in rows]; t = sum(x[0] for x in s)
            print(f"K={k} {'siblings+own' if share else 'own text    '} n={n_min} draft={d:2d}: {base/t:.2f}x as fast as no drafting, accepted {100*sum(x[4] for x in s)/max(1,sum(x[3] for x in s)):.0f}% of drafts, share of tokens from drafts {100*sum(x[4] for x in s)/sum(x[2] for x in s):.0f}%", flush=True)
