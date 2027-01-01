"""Intent: single-user time and accuracy of an engine without a patch, plain against the sure stop client, on the live AIME problems.
Usage: live_proxy.py <engine url> <family> <problems.jsonl> <out.jsonl> <count> [thinking limit] [model name]   Constraints: one request at a time; both modes use the same route, prompt, sampling (model defaults) and seed; the mode that goes first alternates per problem.
Boundary conditions: finished (id, mode) pairs are skipped on a re-run; an error is stored as a wrong answer; without a boxed answer in the final text the agreed probe answer counts, for the plain mode a greedy probe after the run (not timed)."""
import json, os, sys, time
sys.path.insert(0, '../proxy')
from fj_report import answer
from grade import same
from live import question
from sure_stop import FAMILIES, Engine, Rule, collect, first_group, render, solve

def main():
    """Intent: CLI entry. Constraints: see the header. Boundary conditions: see the header."""
    url, fam, src, dst, n = sys.argv[1:6]; limit = int(sys.argv[6]) if len(sys.argv) > 6 else 12000; e, f = Engine(url, sys.argv[7] if len(sys.argv) > 7 else ''), FAMILIES[fam]
    done = {(j['id'], j['mode']) for j in map(json.loads, open(dst, encoding='utf8'))} if os.path.exists(dst) else set()
    for i, l in enumerate(list(open(src, encoding='utf8'))[:int(n)]):
        r = json.loads(l); p = render(f, [{'role': 'user', 'content': question(r['prompt'])}]); modes = [('plain', Rule(every=0, think_limit=limit)), ('sure', Rule(think_limit=limit))]
        for mode, rule in modes[::-1] if i % 2 else modes:
            if (r['id'], mode) in done: continue
            t = time.time()
            try: x = solve(e, f, p, rule, seed=7)
            except (RuntimeError, OSError) as err: x = {'content': '', 'reasoning': '', 'reason': 'error', 'answer': '', 'error': str(err)}
            t = time.time() - t; a, how = answer(x['content']), 'text'
            if not a and x['reason'] != 'error':
                a, how = x['answer'] or first_group(collect(e.stream(p + x['reasoning'] + f.think_end + f.probe, 48, temperature=0))[0] + '}') or '', 'forced'
            row = dict(id=r['id'], mode=mode, s=round(t, 2), ok=same(a, r['answer']), answer=a, how=how, gold=r['answer'], **{k: x.get(k) for k in ('reason', 'tokens', 'probes', 'probe_s', 'finish', 'error', 'content')}, think_chars=len(x['reasoning']))
            open(dst, 'a', encoding='utf8').write(json.dumps(row, ensure_ascii=False) + '\n'); print({k: v for k, v in row.items() if k != 'content'}, flush=True)

if __name__ == '__main__': main()
