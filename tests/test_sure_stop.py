"""Intent: test the sure stop against a fake engine over real HTTP. Usage: python test_sure_stop.py. Constraints: standard library, no model. Boundary conditions: covers a model that gets sure, one that never does, thinking that ends by itself, and an engine error."""
import http.server, json, pathlib, sys, threading
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / 'proxy'))
from sure_stop import FAMILIES, Engine, Rule, first_group, handler, normal, render, solve

F = FAMILIES['mistral']


class Fake(http.server.BaseHTTPRequestHandler):
    """Intent: an engine that writes 'w ' per token, is sure after `sure_at` tokens and ends its thinking after `end_at`. Constraints: probes are recognised by the probe text. Boundary conditions: a prompt with BAD gives 500."""
    sure_at, end_at, calls = 1000, 9999, []

    def log_message(self, *a):
        """Intent: no log. Constraints: none. Boundary conditions: none."""

    def do_POST(self):
        """Intent: one completion as server-sent events. Constraints: see the class. Boundary conditions: see the class."""
        q = json.loads(self.rfile.read(int(self.headers['Content-Length']))); p = q['prompt']; Fake.calls.append(q)
        if 'BAD' in p: self.send_response(500); self.end_headers(); self.wfile.write(b'broken'); return
        n = p.count('w '); out, finish = [], 'length'
        if p.endswith(F.probe): out, finish = ['{4', '2' if n >= self.sure_at else str(q['seed']), '} and more'], 'stop'
        elif F.think_end in p: out, finish = ['The answer is ', '\\boxed{42}'], 'stop'
        else:
            for _ in range(q['max_tokens']):
                if n == self.end_at: out += [F.think_end, 'Own end \\boxed{7}']; finish = 'stop'; break
                out.append('w '); n += 1
        self.send_response(200); self.end_headers()
        try:
            for t in out: self.wfile.write(b'data: ' + json.dumps({'choices': [{'text': t, 'finish_reason': None}]}).encode() + b'\n\n')
            self.wfile.write(b': keep-alive\n\ndata: ' + json.dumps({'choices': [{'text': '', 'finish_reason': finish}], 'usage': {'completion_tokens': len(out)}}).encode() + b'\n\ndata: [DONE]\n\n')
        except OSError: pass


def serve(h):
    """Intent: a server on a free port. Constraints: daemon thread. Boundary conditions: none."""
    s = http.server.ThreadingHTTPServer(('127.0.0.1', 0), h); threading.Thread(target=s.serve_forever, daemon=True).start(); return f'http://127.0.0.1:{s.server_port}'


e = Engine(serve(Fake)); P = render(F, [{'role': 'system', 'content': 'S'}, {'role': 'user', 'content': 'Q'}])
assert P == '[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Q[/INST][THINK]', P
r = solve(e, F, P, Rule(100, 2, 5, 5000)); assert (r['reason'], r['answer'], r['content']) == ('sure', '42', 'The answer is \\boxed{42}') and r['reasoning'].count('w ') == 1200, r
Fake.sure_at = 9999; r = solve(e, F, P, Rule(100, 2, 5, 2000)); assert r['reason'] == 'limit' and r['reasoning'].count('w ') == 2000 and r['answer'] == '' and r['probes'] == 20, r
Fake.end_at = 250; r = solve(e, F, P, Rule(100, 2, 5, 2000)); assert (r['reason'], r['content']) == ('end', 'Own end \\boxed{7}') and r['reasoning'].count('w ') == 250, r
Fake.calls.clear(); r = solve(e, F, P, Rule(0)); assert r['reason'] == 'end' and len(Fake.calls) == 1 and r['probes'] == 0, r
try: solve(e, F, 'BAD', Rule()); assert False
except RuntimeError as x: assert 'broken' in str(x)
assert first_group(' {\\frac{1}{2}} x') == '\\frac{1}{2}' and first_group('{12') is None and first_group('is 12') == '' and first_group('') is None and not F.probe.endswith('{') and normal('$\\dfrac{1}{2}$.') == normal('\\frac{1}{2}')
import urllib.request, urllib.error
url = serve(handler(e, F, Rule(100, 2, 5, 5000))) + '/v1/chat/completions'; Fake.sure_at, Fake.end_at = 1000, 9999
post = lambda b: json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(b).encode())))
j = post({'messages': [{'role': 'user', 'content': 'Q'}]}); assert j['sure_stop']['reason'] == 'sure' and j['choices'][0]['message']['content'].endswith('42}'), j
for bad, code in (({'messages': []}, 400), ({'messages': [{'role': 'user', 'content': 'BAD'}]}, 502)):
    try: post(bad); assert False
    except urllib.error.HTTPError as x: assert x.code == code, x
print('all sure stop tests passed')
