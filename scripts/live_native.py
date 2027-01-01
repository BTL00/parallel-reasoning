"""Intent: single-user time and accuracy of Strata with the built-in reasoning_sure_stop, plain against stop, through the normal chat route.
Usage: live_native.py <engine url> <problems.jsonl> <out.jsonl> <count> [max tokens] [effort]   Constraints: one request at a time; both modes send the same request except the one field; the mode that goes first alternates per problem.
Boundary conditions: finished (id, mode) pairs are skipped on a re-run; an HTTP error is stored as a wrong answer with its text; no boxed answer counts as wrong."""
import json, os, sys, time, urllib.error, urllib.request
from fj_report import answer
from grade import same
from live import question

def ask(url, text, stop, limit, effort):
    """Intent: one chat request, the parsed JSON. Constraints: not streamed, fixed seed. Boundary conditions: HTTP errors raise RuntimeError with the server's text."""
    body = {'messages': [{'role': 'user', 'content': text}], 'max_tokens': limit, 'seed': 7, 'reasoning_effort': effort, 'reasoning_sure_stop': stop}
    try: return json.load(urllib.request.urlopen(urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=1800))
    except urllib.error.HTTPError as e: raise RuntimeError(f'{e.code}: {e.read(500).decode("utf8", "replace")}') from None

def main():
    """Intent: CLI entry. Constraints: see the header. Boundary conditions: see the header."""
    url, src, dst, n = sys.argv[1:5]; limit = int(sys.argv[5]) if len(sys.argv) > 5 else 14000; effort = sys.argv[6] if len(sys.argv) > 6 else 'high'
    done = {(j['id'], j['mode']) for j in map(json.loads, open(dst, encoding='utf8'))} if os.path.exists(dst) else set()
    for i, l in enumerate(list(open(src, encoding='utf8'))[:int(n)]):
        r = json.loads(l); modes = [('plain', False), ('sure', True)]
        for mode, stop in modes[::-1] if i % 2 else modes:
            if (r['id'], mode) in done: continue
            t, err, msg, x = time.time(), None, {}, {}
            try: x = ask(url, question(r['prompt']), stop, limit, effort); msg = x['choices'][0]['message']
            except (RuntimeError, OSError, KeyError, ValueError) as e: err = f'{type(e).__name__}: {e}'
            t = time.time() - t; a = answer(msg.get('content') or '')
            row = dict(id=r['id'], mode=mode, s=round(t, 2), ok=same(a, r['answer']), answer=a, how='text', gold=r['answer'], tokens=(x.get('usage') or {}).get('completion_tokens'), finish=(x.get('choices') or [{}])[0].get('finish_reason'),
                       error=err, think_chars=len(msg.get('reasoning_content') or ''), timings=x.get('timings'), content=msg.get('content'))
            open(dst, 'a', encoding='utf8').write(json.dumps(row, ensure_ascii=False) + '\n'); print({k: v for k, v in row.items() if k not in ('content', 'timings')}, flush=True)

if __name__ == '__main__': main()
