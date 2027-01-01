"""Intent: thinking speed of a llama-server for one user, with the draft acceptance. Usage: tps.py <port> <problems.jsonl> <count> <tokens>
Constraints: one request at a time; the sampling of live.py; only the decoding time of the server counts. Boundary conditions: an HTTP error raises; no drafter gives acceptance 0."""
import json, sys, urllib.request
sys.path.insert(0, '/'.join(__file__.replace('\\', '/').split('/')[:-1]))
from live import question
port, src, n, t = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); tok = ms = dr = ac = 0
for l in list(open(src, encoding='utf8'))[:n]:
    b = {'messages': [{'role': 'user', 'content': question(json.loads(l)['prompt'])}], 'temperature': 0.8, 'top_k': 20, 'top_p': 0.95, 'min_p': 0, 'seed': 7, 'max_tokens': t, 'cache_prompt': False}
    r = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=600))['timings']
    tok += r['predicted_n']; ms += r['predicted_ms']; dr += r.get('draft_n', 0); ac += r.get('draft_n_accepted', 0)
print(f'  {tok} tokens, {tok / ms * 1000:.1f} t/s, drafts accepted {ac}/{dr}', flush=True)
