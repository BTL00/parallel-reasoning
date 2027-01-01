"""Intent: compare the four Parason runs on the problems that all of them have: time, accuracy, tokens, longest path, and speed against each baseline with a bootstrap interval.
Constraints: read-only; paired over problems; fixed seed. Boundary conditions: no common problem raises SystemExit; a request that hit the limit counts with its text.
Usage: parason_report.py <run prefix> <problems>
"""
import json, statistics as st, sys
from fj_report import answer, load
from grade import same
from live_report import interval

def main():
    """Intent: CLI entry. Constraints: see the header. Boundary conditions: see the header."""
    prefix, problems = sys.argv[1:3]
    gold = {j['id']: j['answer'] for j in map(json.loads, open(problems, encoding='utf8'))}
    runs = {m: load(f'{prefix}-{m}-math5.jsonl') for m in ('base', 'plain', 'parallel', 'cut1')}
    ids = sorted(set.intersection(*(set(r) for r in runs.values())))
    if not ids: raise SystemExit('no common problem yet')
    print(len(ids), 'common problems')
    for m, r in runs.items():
        speed = lambda b: (lambda s: sum(runs[b][i]['ms'] for i in s) / sum(r[i]['ms'] for i in s))
        mean = lambda k: st.mean(r[i][k] for i in ids)
        print(f"{m:9s} {mean('ms')/1000:6.1f} s, median {st.median(r[i]['ms'] for i in ids)/1000:6.1f} s, correct {sum(bool(same(answer(r[i]['text']), gold[i])) for i in ids)}, tokens {mean('tokens'):6.0f}, longest path {mean('critical'):6.0f}, forks {mean('forks'):.1f}, limit {sum(r[i]['reason'] != 'stop' for i in ids)}",
              *(f"| vs {b} {speed(b)(ids):.2f}x [{interval(ids, speed(b))[0]:.2f}, {interval(ids, speed(b))[1]:.2f}]" for b in ('base', 'plain')))

if __name__ == '__main__': main()
