"""Intent: single-user wall-clock and accuracy of llama-server with and without parallel_reasoning, over HTTP as a real client sees it.
LIVE_SEED in the environment changes the sampling seed (default 7). Constraints: one request at a time, same thinking budget and ROOM tokens for the final text in all modes, modes alternate per problem so drift hits both; questions come from the prompt file.
  The answer is the last \\boxed{} of the final text. If the text was cut off before it, the voted answer of the group counts, and for one chain the answer that the same probe text gets after its reasoning (not timed).
Boundary conditions: re-run skips finished (id, mode) pairs; an HTTP error is stored as a wrong answer with its text, never dropped.
Usage: live.py <port> <problems.jsonl> <out.jsonl> <count> <budget> <json: mode name to parallel_reasoning object or null>
"""
import json, os, re, sys, time, urllib.request, urllib.error
from fj_report import answer
from grade import same

ROOM = 1024
PROBES = {'<|eot|>': '<|eom|><|start|>assistant to=user<|message|>**Final Answer:** \\boxed', '': '\n</think>\n\n**Final Answer:** \\boxed'}  # no open brace: '{D' is one token in many vocabularies

def ask(port, body, path='v1/chat/completions'):
    """Intent: one POST request. Constraints: blocking. Boundary conditions: an HTTP error returns {'error': text}."""
    r = urllib.request.Request(f'http://127.0.0.1:{port}/{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(r, timeout=1800) as f: return json.load(f)
    except urllib.error.HTTPError as e: return {'error': e.read().decode('utf8', 'replace')}

def forced(port, messages, reasoning):
    """Intent: the answer that one chain gives when it must answer now. Constraints: greedy, the probe text of the server; the first key of PROBES found in the prompt tells the template. Boundary conditions: an error, no brace or an open brace gives ''."""
    p = ask(port, {'messages': messages}, 'apply-template').get('prompt', '')
    return answer('\\boxed' + ask(port, {'prompt': p + reasoning + next(v for k, v in PROBES.items() if k in p), 'n_predict': 48, 'temperature': 0, 'cache_prompt': False}, 'completion').get('content', '').lstrip()).strip()

def question(prompt):
    """Intent: the user text of a rendered ChatML prompt. Constraints: last user turn. Boundary conditions: no user turn raises ValueError."""
    m = re.findall(r'<\|im_start\|>user\n(.*?)<\|im_end\|>', prompt, re.S)
    if not m: raise ValueError('no user turn')
    return m[-1]

def main():
    """Intent: CLI entry. Constraints: see the header. Boundary conditions: see the header."""
    port, src, dst, n, budget, modes = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), json.loads(sys.argv[6])
    done = {(j['id'], j['mode']) for j in map(json.loads, open(dst, encoding='utf8'))} if os.path.exists(dst) else set()
    for l in list(open(src, encoding='utf8'))[:n]:
        r = json.loads(l)
        for mode, pr in modes.items():
            if (r['id'], mode) in done: continue
            body = {'messages': [{'role': 'user', 'content': question(r['prompt'])}], 'temperature': 0.8, 'top_k': 20, 'top_p': 0.95, 'min_p': 0, 'seed': int(os.environ.get('LIVE_SEED', 7)),
                    'reasoning_budget_tokens': budget, 'max_tokens': budget + ROOM, 'cache_prompt': False}
            if pr: body['parallel_reasoning'] = pr
            t = time.time(); j = ask(port, body); t = time.time() - t
            c = j['choices'][0] if 'choices' in j else {'message': {'content': ''}, 'finish_reason': 'error'}
            a, how = answer(c['message'].get('content') or ''), 'text'
            info = c.get('parallel_reasoning') or j.get('parallel_reasoning')
            if not a:
                how = 'forced'
                a = info.get('answer', '') if info else forced(port, body['messages'], c['message'].get('reasoning_content') or '')
            row = dict(id=r['id'], mode=mode, s=round(t, 2), ok=same(a, r['answer']), answer=a, how=how, gold=r['answer'], finish=c['finish_reason'], usage=j.get('usage'),
                       info=info, error=j.get('error'), content=c['message'].get('content'))
            open(dst, 'a', encoding='utf8').write(json.dumps(row, ensure_ascii=False) + '\n')
            print(r['id'], mode, row['s'], row['ok'], a, how, row['info'], row['error'], flush=True)

if __name__ == '__main__': main()
