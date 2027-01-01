"""Intent: compare fork-join runs: accuracy, wall-clock, tokens, critical path. Constraints: speedups are paired over the ids that both runs finished.
Boundary conditions: missing files are skipped; unfinished last lines are ignored; a request that hit the limit counts as finished with its text.
"""
import json, os, re, statistics as st, sys
from grade import same

def answer(text):
    """Intent: the last boxed answer. Constraints: balanced braces. Boundary conditions: none found gives ''."""
    at = text.rfind('\\boxed{')
    if at < 0: return ''
    i = at + 7; depth = 1
    for j in range(i, len(text)):
        depth += (text[j] == '{') - (text[j] == '}')
        if depth == 0: return text[i:j]
    return ''

def load(path):
    """Intent: results by id. Constraints: last line wins. Boundary conditions: missing file gives {}."""
    out = {}
    if os.path.exists(path):
        for l in open(path, encoding='utf8'):
            try: j = json.loads(l); out[j['id']] = j
            except ValueError: pass
    return out

def main(prefix):
    """Intent: one block per data set. Constraints: file names are <prefix>-<mode>-<set>[-seed].jsonl. Boundary conditions: empty sets print nothing."""
    for d in ('math5', 'aime25'):
        gold = {json.loads(l)['id']: json.loads(l)['answer'] for l in open(f'../data/npr-{d}.jsonl', encoding='utf8')}
        runs = {m: load(f'../out/{prefix}-{m}-{d}.jsonl') for m in ('parallel', 'serial', 'plain')}
        for m, r in runs.items():
            if not r: continue
            v = r.values(); f = lambda k: st.mean(x[k] for x in v)
            print(f"{d:7s}{m:9s} n={len(r):3d} acc {100*st.mean(same(answer(x['text']), gold[i]) for i, x in r.items()):5.1f}%  {f('ms')/1000:6.1f} s  tokens {f('tokens'):6.0f}  critical {f('critical'):6.0f}  forks {f('forks'):4.1f}  {1000*sum(x['tokens'] for x in v)/sum(x['ms'] for x in v):5.0f} t/s  limit {sum(x['reason']=='limit' for x in v)}")
        for b in ('serial', 'plain'):
            ids = runs['parallel'].keys() & runs[b].keys()
            if ids:
                s = lambda m: sum(runs[m][i]['ms'] for i in ids)
                print(f"   parallel vs {b}: {s(b)/s('parallel'):.2f}x total, {st.median(runs[b][i]['ms']/runs['parallel'][i]['ms'] for i in ids):.2f}x median over {len(ids)}")

if __name__ == '__main__': main(sys.argv[1] if len(sys.argv) > 1 else 'time')
