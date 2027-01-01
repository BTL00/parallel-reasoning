"""Intent: compare two modes of a live test question by question: time ratio with a 95 % bootstrap interval, accuracy, tokens. Usage: pair_report.py <live.jsonl> [mode a] [mode b]   (ratio = time of a / time of b)
Constraints: only questions that have both modes; total time, not the mean of ratios; fixed bootstrap seed. Boundary conditions: rows with an error are counted and named; no common question ends with a message."""
import collections, json, random, sys

def main():
    """Intent: CLI entry. Constraints: see the header. Boundary conditions: see the header."""
    a, b = (sys.argv[2:4] + ['plain', 'sure'])[:2] if len(sys.argv) > 3 else ('plain', 'sure'); d = {}
    for l in open(sys.argv[1], encoding='utf8'): r = json.loads(l); d.setdefault(r['id'], {})[r['mode']] = r
    p = [(x[a], x[b]) for x in d.values() if a in x and b in x]
    if not p: sys.exit('no question has both modes')
    f = lambda q: sum(x['s'] for x, _ in q) / sum(y['s'] for _, y in q); g = random.Random(1); s = sorted(f([g.choice(p) for _ in p]) for _ in range(10000)); m = len(p)
    print(f"n={m}  {a}/{b} time {f(p):.3f}x  95% [{s[250]:.2f}, {s[9749]:.2f}]"); w = [(int(x['ok']), int(y['ok'])) for x, y in p]
    for i, k in enumerate((a, b)):
        q = [x[i] for x in p]; print(f"  {k:6} correct {sum(r['ok'] for r in q)}/{m}  time {sum(r['s'] for r in q):.1f} s  mean {sum(r['s'] for r in q)/m:.2f} s  tokens {sum(r.get('tokens') or 0 for r in q)}  errors {sum(bool(r.get('error')) for r in q)}  reasons {dict(collections.Counter(r.get('reason') or r.get('finish') for r in q))}")
    print(f"  only {a} correct: {w.count((1, 0))}, only {b} correct: {w.count((0, 1))}; probe time {sum(y.get('probe_s') or 0 for _, y in p):.1f} s")

if __name__ == '__main__': main()
