"""Intent: table of a live.py run: time, speed and accuracy of every mode against `seq`, with paired bootstrap intervals over problems.
Constraints: only problems that have all modes count, so every mode sees the same problems; fixed seed; read-only.
Boundary conditions: no complete problem raises SystemExit; rows of the first protocol have no `how` and count as not forced; HTTP errors are counted and shown, they stay in the statistics as wrong answers.
Usage: live_report.py <live.jsonl>
"""
import json, random, statistics as st, sys

def load(path):
    """Intent: rows by problem and mode. Constraints: a later row replaces an earlier one. Boundary conditions: problems without all modes are dropped."""
    by = {}
    for r in map(json.loads, open(path, encoding='utf8')): by.setdefault(r['id'], {})[r['mode']] = r
    modes = list(dict.fromkeys(m for v in by.values() for m in v))
    return modes, [v for v in by.values() if len(v) == len(modes)]

def interval(rows, f):
    """Intent: 95% bootstrap interval of statistic f over problems. Constraints: 10000 resamples, seed 0. Boundary conditions: rows must not be empty."""
    rnd = random.Random(0); s = sorted(f(rnd.choices(rows, k=len(rows))) for _ in range(10000))
    return s[250], s[9749]

def main():
    """Intent: CLI entry. Constraints: see the header. Boundary conditions: see the header."""
    modes, rows = load(sys.argv[1])
    if not rows: raise SystemExit('no problem has all modes yet')
    print(f'{len(rows)} problems')
    for m in modes:
        speed = lambda b: sum(v['seq']['s'] for v in b) / sum(v[m]['s'] for v in b)
        gain = lambda b: 100 * st.mean(v[m]['ok'] - v['seq']['ok'] for v in b)
        (a, b), (c, d) = interval(rows, speed), interval(rows, gain)
        won = sum(v[m]['ok'] and not v['seq']['ok'] for v in rows); lost = sum(v['seq']['ok'] and not v[m]['ok'] for v in rows)
        reasons = [(v[m]['info'] or {}).get('reason', '-') for v in rows]
        print(f"| {m} | {st.mean(v[m]['s'] for v in rows):.1f} s | {st.median(v[m]['s'] for v in rows):.1f} s | {speed(rows):.2f}x [{a:.2f}, {b:.2f}] | {sum(v[m]['ok'] for v in rows)} of {len(rows)} | {gain(rows):+.1f} [{c:+.1f}, {d:+.1f}], {won} gained {lost} lost |",
              'forced', sum(v[m].get('how') == 'forced' for v in rows), 'errors', sum(bool(v[m]['error']) for v in rows), {k: reasons.count(k) for k in set(reasons)}, 'slower', sum(v[m]['s'] > v['seq']['s'] for v in rows))

if __name__ == '__main__': main()
