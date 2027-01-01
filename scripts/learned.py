"""Intent: can a small learned stop beat the hand-set rule "p_min and stable"? A logistic regression reads the history of the probes and gives the chance that the current answer is the answer at the end of the chain.
Usage: learned.py   Constraints: offline; fitted and thresholds chosen on the old recordings only (260 MMLU-Pro per model), judged once on the 260 confirmation questions and on MATH; the label is the chain's own end, never the gold answer; features use the past only.
Boundary conditions: an empty answer never stops a chain; a chain without a stop ends as recorded; the same bootstrap draws serve both rules, so their difference is paired."""
import math, random, statistics as st
import numpy as np
from grade import same
from replay import PROBE_LATENCY, load
F = 350
O = '../results/'; D = '../data/'
SETS = {'casc old': ('bank-mmlu260-cascade', 'mmlu-big-260'), 'glim old': ('bank-mmlu260-glimmer', 'mmlu-big-260'), 'casc new': ('bank-mmluconf260-cascade', 'mmlu-confirm-260'),
        'glim new': ('bank-mmluconf260-glimmer', 'mmlu-confirm-260'), 'glim MATH': ('bank-math134-glimmer', 'smol-math5')}

def features(c):
    """Intent: one row per probe of a chain. Constraints: row i sees probes 0..i. Boundary conditions: an empty answer counts as probability 0 and breaks the run."""
    rows, run, last, changes, seen, hist = [], 0, None, 0, {}, []
    for n, a, p, end in c:
        if end: break
        p = p if a else 0.0; new = not a or a != last; changes += bool(new and last); run = 1 if new else run + 1; last = a
        seen[a] = seen.get(a, 0) + p; hist = [p] if new else hist + [p]
        lo = -math.log10(max(1 - p, 1e-4)); w = hist[-3:]
        rows.append([lo, -math.log10(max(1 - min(w), 1e-4)), -math.log10(max(1 - st.mean(hist), 1e-4)), min(run, 24) ** .5, math.log2(n / 128 + 1), changes ** .5, seen[a] / (sum(seen.values()) + 1e-9), len(seen) ** .5, float(run == 1), float(run >= 3)])
    return np.array(rows).reshape(-1, 10)

def fit(X, y, w, l2=1.0):
    """Intent: weighted logistic regression by Newton steps. Constraints: inputs are standardised here, the intercept is not penalised. Boundary conditions: 30 steps at most, a tiny ridge keeps the matrix regular."""
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[np.ones(len(X)), (X - mu) / sd]; b = np.zeros(Z.shape[1]); R = np.eye(len(b)) * l2; R[0, 0] = 1e-6
    for _ in range(30):
        q = 1 / (1 + np.exp(-Z @ b)); step = np.linalg.solve(Z.T @ (Z * (w * q * (1 - q))[:, None]) + R, Z.T @ (w * (y - q)) - R @ b); b += step
        if abs(step).max() < 1e-8: break
    return lambda x: 1 / (1 + np.exp(-np.c_[np.ones(len(x)), (x - mu) / sd] @ b)) if len(x) else np.zeros(0)

def outcome(c, gold, at):
    """Intent: (full tokens, tokens with the stop, change of correctness). Constraints: `at` is a probe index or None. Boundary conditions: a stop never costs more than the chain itself."""
    n, a = (c[at][0] + PROBE_LATENCY, c[at][1]) if at is not None else (c[-1][0], c[-1][1])
    return c[-1][0] + F, min(n, c[-1][0]) + F, 100 * (same(a, gold) - same(c[-1][1], gold))

def first(mask):
    """Intent: index of the first True. Constraints: none, pure. Boundary conditions: no True gives None."""
    i = np.flatnonzero(mask); return int(i[0]) if len(i) else None

def hand(c, p_min, k):
    """Intent: the hand-set rule as a stop index. Constraints: past only. Boundary conditions: no stop gives None."""
    run, last = 0, None
    for i, (n, a, p, end) in enumerate(c):
        if end: return None
        run = run + 1 if a and a == last else int(bool(a)); last = a
        if run >= k and p >= p_min: return i
    return None

DATA = {}
for name, (b, q) in SETS.items():
    ok, gold, _ = load(O + b + '.jsonl', D + q + '.jsonl'); DATA[name] = [(ch, gold[i], features(ch)) for i in sorted(ok) for ch in ok[i]]

def table(rows):
    """Intent: speed and accuracy change with 95% bootstrap intervals. Constraints: 2000 fixed draws. Boundary conditions: none, callers pass at least one row."""
    r = np.array(rows); B = np.random.default_rng(0).integers(0, len(r), (2000, len(r))); s = r[B].sum(1); q = lambda v: np.percentile(v, [2.5, 97.5])
    a, b = q(s[:, 0] / s[:, 1]), q(s[:, 2] / len(r)); return f'{r[:, 0].sum() / r[:, 1].sum():.2f}x [{a[0]:.2f}, {a[1]:.2f}] {r[:, 2].mean():+.1f} [{b[0]:+.1f}, {b[1]:+.1f}]'

def training(names):
    """Intent: stacked rows, labels and weights. Constraints: every chain has the same total weight. Boundary conditions: chains without probes add nothing."""
    X, y, w, g = [], [], [], []
    for z, (c, _, f) in enumerate(d for n in names for d in DATA[n]):
        for i in range(len(f)): X.append(f[i]); y.append(bool(c[i][1]) and same(c[i][1], c[-1][1])); w.append(1 / len(f)); g.append(z)
    return np.array(X), np.array(y, float), np.array(w) * 10, np.array(g)

old = ['casc old', 'glim old']; X, y, w, g = training(old); allc = [d for n in old for d in DATA[n]]; fold = np.random.default_rng(1).integers(0, 5, len(allc))
cv = {}  # out-of-fold scores of the old recordings, the thresholds are chosen on them
for k in range(5):
    m = fit(X[fold[g] != k], y[fold[g] != k], w[fold[g] != k])
    for z in np.flatnonzero(fold == k): cv[z] = m(allc[z][2])
nonempty = lambda c, n: np.array([bool(x[1]) for x in c[:n]], bool)
def rows_at(cs, scores, t): return [outcome(c, gd, first((s >= t) & nonempty(c, len(s)))) for (c, gd, _), s in zip(cs, scores)]
speed = lambda r: sum(x[0] for x in r) / sum(x[1] for x in r)
model = fit(X, y, w); sc = [cv[z] for z in range(len(allc))]; grid = sorted(set(np.round(np.quantile(np.concatenate(sc), np.linspace(.02, .9999, 400)), 6)))
for p_min, k in ((.95, 3), (.99, 3)):
    h = {n: [outcome(c, gd, hand(c, p_min, k)) for c, gd, _ in DATA[n]] for n in SETS}; target = speed(h['casc old'] + h['glim old'])
    t = min(grid, key=lambda t: abs(speed(rows_at(allc, sc, t)) - target)); print(f'\nhand rule p {p_min}, {k} probes; learned threshold {t:.4f}, matched on the old recordings (cross-validated)')
    for n in SETS:
        s = [cv[z + (0 if n == 'casc old' else len(DATA['casc old']))] for z in range(len(DATA[n]))] if n in old else [model(f) for _, _, f in DATA[n]]
        l = rows_at(DATA[n], s, t); print(f'  {n:10} hand {table(h[n]):42} learned {table(l)}')
