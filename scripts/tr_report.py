"""Intent: compare fork-join runs of transfer/ with their baseline: time, accuracy, tokens, longest path, forks and speed with a bootstrap interval.
Constraints: read-only; only problems that all named runs have; fixed seed. Boundary conditions: no common problem raises SystemExit; a request at the limit counts with its text.
Usage: tr_report.py <problems.jsonl> <baseline.jsonl> <run.jsonl>...   (from lab/)"""
import json, statistics as st, sys
from fj_report import answer, load
from grade import same
from live_report import interval

def main():
    """Intent: CLI entry. Constraints: see the header. Boundary conditions: see the header."""
    gold = {j['id']: j['answer'] for j in map(json.loads, open(sys.argv[1], encoding='utf8'))}; runs = {p.split('/')[-1][:-6]: load(p) for p in sys.argv[2:]}; base = next(iter(runs))
    ids = sorted(set.intersection(*(set(r) for r in runs.values())))
    if not ids: raise SystemExit('no common problem yet')
    print(len(ids), 'common problems')
    for m, r in runs.items():
        speed = lambda s: sum(runs[base][i]['ms'] for i in s) / sum(r[i]['ms'] for i in s); mean = lambda k: st.mean(r[i][k] for i in ids); lo, hi = interval(ids, speed)
        print(f"{m:10s} {mean('ms')/1000:6.1f} s, median {st.median(r[i]['ms'] for i in ids)/1000:6.1f} s, {speed(ids):.2f}x [{lo:.2f}, {hi:.2f}], correct {sum(bool(same(answer(r[i]['text']), gold[i])) for i in ids)}, tokens {mean('tokens'):6.0f}, path {mean('critical'):6.0f}, forks {mean('forks'):.1f}, not finished {sum(r[i]['reason'] != 'stop' for i in ids)}")

if __name__ == '__main__': main()
