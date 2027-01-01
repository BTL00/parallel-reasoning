"""Intent: check that drafts together with probes do not change the text of a chain: greedy plain decoding against greedy decoding with a probe that can never stop the chain. Usage: casc-exact.py <port> <problems.jsonl> <count> <tokens>
Constraints: temperature 0 and p_min 1 with a long row, so the group never decides early; prints the first position where the texts differ and the speed of both. Boundary conditions: small numeric differences of the batch shape can change a text late, a broken state changes it soon after the first probe."""
import json, sys, time
from live import ask, question
port, src, n, t = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
for l in list(open(src, encoding='utf8'))[:n]:
    q = json.loads(l); b = {'messages': [{'role': 'user', 'content': question(q['prompt'])}], 'temperature': 0, 'max_tokens': t, 'cache_prompt': False}; r = []
    for pr in (None, {'n': 1, 'agree': 1, 'stable': 1000, 'p_min': 1.0, 'probe_interval': 128}):
        t0 = time.time(); j = ask(port, {**b, **({'parallel_reasoning': pr} if pr else {})}); s = time.time() - t0
        if 'choices' not in j: raise SystemExit(str(j)[:500])
        m = j['choices'][0]['message']; r.append(((m.get('reasoning_content') or '') + (m.get('content') or ''), t / s, j.get('timings', {}).get('draft_n_accepted')))
    a, c = r[0][0], r[1][0]; k = next((i for i, (x, y) in enumerate(zip(a, c)) if x != y), min(len(a), len(c)))
    print(q['id'], f'same up to character {k} of {len(a)}/{len(c)}, {r[0][1]:.0f} and {r[1][1]:.0f} t/s, accepted {r[0][2]} {r[1][2]}', flush=True)
