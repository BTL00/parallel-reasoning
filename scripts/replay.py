"""Intent: replay stop rules on recorded chains (bank files) and compare latency and accuracy with one sequential chain.
Constraints: offline and deterministic; step time depends only on the number of live chains (measured curve); probes add no steps
  except their own length; every rule sees only events that would have happened before its decision.
Boundary conditions: problems without all chains finished are skipped and counted; a rule that never fires falls back to a vote at the end.
"""
from grade import same
import argparse, collections, itertools, json, random, re, statistics as st

PROBE_LATENCY = 16  # decoding steps from fork to answer (probe prompt plus a short answer)

def norm(s):
    """Intent: comparable short answers. Constraints: formatting only. Boundary conditions: None becomes ''."""
    s = re.sub(r'\\(left|right|,|!|;)', '', s or '').replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac')
    s = re.sub(r'\\text\{([^}]*)\}', r'\1', s); s = re.sub(r'[\s$,]', '', s).rstrip('.')
    s = s.replace('^{\\circ}', '').replace('^\\circ', '').replace('\\%', '').replace('%', '')
    s = re.sub(r'\\frac(\d)(\d)', r'\\frac{\1}{\2}', s)
    return s.lstrip('0') or s if s.isdigit() else s

def load(bank, data):
    """Intent: chains as sorted event lists. Constraints: one dict per problem id. Boundary conditions: truncated last line is ignored."""
    gold = {}
    for l in open(data, encoding='utf8'):
        j = json.loads(l); gold[j['id']] = j['answer']
    ev = collections.defaultdict(lambda: collections.defaultdict(list)); ended = collections.Counter()
    for l in open(bank, encoding='utf8'):
        try: j = json.loads(l)
        except ValueError: continue
        if j['type'] in ('probe', 'end'):
            ev[j['id']][j['chain']].append((j['n'], norm(j['answer']), j['p'], j['type'] == 'end')); ended[j['id']] += j['type'] == 'end'
    n = max(ended.values(), default=0)
    ok = {i: [sorted(c) for _, c in sorted(ch.items())] for i, ch in ev.items() if ended[i] == n}
    return ok, gold, n

def speed_curve(points):
    """Intent: seconds per step for k live chains by linear interpolation. Constraints: points maps chains to total t/s. Boundary conditions: outside the range the ends are used."""
    ks = sorted(points); sec = {k: k / points[k] for k in ks}
    def f(k):
        k = min(max(k, ks[0]), ks[-1])
        for a, b in zip(ks, ks[1:]):
            if a <= k <= b: return sec[a] + (sec[b] - sec[a]) * (k - a) / (b - a)
        return sec[ks[0]]
    return f

def race(chains, rule, sec):
    """Intent: seconds, answer and tokens until the rule fires. Constraints: events in step order, live chains shrink when they end.
    Boundary conditions: no quorum gives the most frequent final answer (ties by probability)."""
    events = sorted((n + PROBE_LATENCY, i, a, p, e) for i, c in enumerate(chains) for n, a, p, e in c)
    state = [dict(a='', s=0, p=0.0, e=False) for _ in chains]
    t, now, live, tokens = 0.0, 0, len(chains), 0
    for n, i, a, p, e in events:
        t += (n - now) * sec(live); tokens += (n - now) * live; now = n
        x = state[i]; x['s'] = x['s'] + 1 if a and a == x['a'] else 1; x['a'], x['p'], x['e'] = a, p, e
        if e: live = max(1, live - 1) if any(not y['e'] for y in state) else live
        ans = rule(state)
        if ans: return t, ans, tokens
    v = collections.Counter(); w = collections.defaultdict(float)
    for x in state:
        if x['a']: v[x['a']] += 1; w[x['a']] += x['p']
    return t, max(v, key=lambda a: (v[a], w[a])) if v else '', tokens

def quorum(agree, stable, pmin=0.0):
    """Intent: stop when `agree` chains hold the same answer. Constraints: a running chain needs `stable` equal probes with probability pmin. Boundary conditions: finished chains always vote."""
    def f(state):
        v = collections.Counter(x['a'] for x in state if x['a'] and (x['e'] or (x['s'] >= stable and x['p'] >= pmin)))
        return next((a for a, k in v.most_common(1) if k >= agree), None)
    return f

def at_end(agree):
    """Intent: same vote but only finished chains count (no probes). Constraints and boundary conditions: as quorum."""
    def f(state):
        v = collections.Counter(x['a'] for x in state if x['a'] and x['e'])
        return next((a for a, k in v.most_common(1) if k >= agree), None)
    return f

def main():
    """Intent: print one line per rule. Constraints: averages over random subsets of chains with a fixed seed. Boundary conditions: too few chains skip the width."""
    a = argparse.ArgumentParser(); a.add_argument('bank'); a.add_argument('data')
    a.add_argument('--curve', default='{"1":58,"4":198,"8":337,"16":496}'); a.add_argument('--draws', type=int, default=30); a = a.parse_args()
    ok, gold, n = load(a.bank, a.data); sec = speed_curve({int(k): v for k, v in json.loads(a.curve).items()}); rnd = random.Random(1)
    seq = [(c[-1][0] * sec(1), same(c[-1][1], gold[i])) for i, ch in ok.items() for c in ch]
    base = st.mean(t for t, _ in seq)
    print(f'{len(ok)} problems, {n} chains; sequential: {base:.1f} s mean, {st.median(t for t, _ in seq):.1f} median, accuracy {100*st.mean(o for _, o in seq):.1f}%')
    rules = {'first to finish': at_end(1), 'finished agree 2': at_end(2), 'finished majority': None}
    for g, s, p in itertools.product((2, 3, 4), (1, 2, 3), (0.0, 0.8)): rules[f'quorum a{g} s{s} p{p}'] = quorum(g, s, p)
    for k in (1, 2, 4, 8):
        if k > n: continue
        for name, r in rules.items():
            if k == 1 and not name.startswith('quorum a2'): continue
            if k == 1: g = quorum(1, int(name.split(' s')[1][0]), float(name.split(' p')[1])); label = name.replace('a2', 'a1')
            else: g, label = r or at_end(k // 2 + 1), name
            res = [(lambda x: (x[0], same(x[1], gold[i]), x[2]))(race(rnd.sample(ch, k), g, sec)) for i, ch in ok.items() for _ in range(a.draws if k < n else 1)]
            t = st.mean(x[0] for x in res)
            print(f'K={k} {label:22s} {t:6.1f} s  speedup {base/t:5.2f}x  accuracy {100*st.mean(x[1] for x in res):5.1f}%  tokens {st.mean(x[2] for x in res):7.0f}')

if __name__ == '__main__':
    main()
