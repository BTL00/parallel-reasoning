"""Intent: one line per run file: accuracy, time, tokens, critical path, and paired speedup against the first file.
Constraints: gold answers come from the given problem file; pairs use the ids present in both files. Boundary conditions: unfinished last lines are ignored.
Usage: runs.py <problems.jsonl> <run.jsonl> [more runs]
"""
import json, statistics as st, sys
from fj_report import answer, load
from grade import same
gold = {json.loads(l)['id']: json.loads(l)['answer'] for l in open(sys.argv[1], encoding='utf8')}
base = None
for p in sys.argv[2:]:
    r = load(p)
    if not r: print(p, 'empty'); continue
    v = list(r.values()); f = lambda k: st.mean(x[k] for x in v); ok = {i: same(answer(x['text']), gold[i]) for i, x in r.items()}
    line = f"{p.split('/')[-1]:32s} n={len(v):3d} acc {100*st.mean(ok.values()):5.1f}%  {f('ms')/1000:6.1f} s mean {st.median(x['ms'] for x in v)/1000:6.1f} median  tokens {f('tokens'):6.0f}  critical {f('critical'):6.0f}  forks {f('forks'):3.1f}  limit {sum(x['reason']=='limit' for x in v)}"
    if base:
        ids = r.keys() & base[0].keys()
        if ids: line += f" | vs first file, n={len(ids)}: THIS run is {sum(base[0][i]['ms'] for i in ids)/sum(r[i]['ms'] for i in ids):.2f}x as fast, acc {100*st.mean(ok[i] for i in ids):.1f} vs {100*st.mean(base[1][i] for i in ids):.1f}"
    else: base = (r, ok)
    print(line)
