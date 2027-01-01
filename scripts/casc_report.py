"""Intent: Nemotron Cascade 3, all modes of the two live runs on the same 30 problems: time, accuracy, speed against plain decoding with a bootstrap interval, and the drift check.
Usage: casc_report.py (from lab/)   Constraints: read-only, paired over problems, fixed seed; `old` is drafting that the server switched off while probes ran. Boundary conditions: problems without all modes are dropped."""
import json, statistics as st
from live_report import interval
rows = {}
for f in ('live-casc-aime', 'live-casc-draft-aime'):
    for r in map(json.loads, open(f'../out/{f}.jsonl', encoding='utf8')): rows.setdefault(r['id'], {})[r['mode']] = r
M = ('seq', 'exit', 'n2a1', 'draft', 'draft+exit'); R = [v for v in rows.values() if all(m in v for m in M)]; print(len(R), 'problems')
for m in M:
    f = lambda b: (lambda s: sum(v[b]['s'] for v in s) / sum(v[m]['s'] for v in s)); g = lambda s: 100 * st.mean(v[m]['ok'] - v['seq']['ok'] for v in s); a, b, c = f('seq'), f('draft'), interval(R, g)
    print(f"{m:11s} {st.mean(v[m]['s'] for v in R):6.1f} s, median {st.median(v[m]['s'] for v in R):6.1f} s, {a(R):.2f}x [{interval(R, a)[0]:.2f}, {interval(R, a)[1]:.2f}], against the drafter {b(R):.2f}x [{interval(R, b)[0]:.2f}, {interval(R, b)[1]:.2f}], correct {sum(v[m]['ok'] for v in R)}, change {g(R):+.1f} points [{c[0]:+.1f}, {c[1]:+.1f}]")
d = [json.loads(l) for l in open('../out/live-casc-draft-aime-drift.jsonl', encoding='utf8')]
if d: print('drift, plain again:', len(d), 'problems,', round(sum(r['s'] for r in d) / sum(rows[r['id']]['seq']['s'] for r in d), 3), 'of the first time')
