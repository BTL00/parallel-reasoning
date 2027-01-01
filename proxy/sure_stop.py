"""Sure stop for any engine: end the thinking of a reasoning model as soon as it is sure of its answer.

Intent: the early stop of the llama.cpp patch for servers that cannot be patched. It needs only a raw text completion route (/v1/completions) that keeps the
  state of the last prompt, such as Strata, vLLM, SGLang or llama.cpp. No log probabilities are needed: every few hundred tokens the model is asked for its
  current answer and the answer is SAMPLED at temperature 1. A model that is not sure gives different answers, so a row of equal draws measures its confidence.
Usage: as a library (solve), or as an OpenAI-compatible server in front of the engine:
  python sure_stop.py --engine http://127.0.0.1:8080 --family chatml --port 9000
Constraints: standard library only; the engine gets one request at a time per conversation; questions need one short final answer that can be compared as text.
Boundary conditions: a model that is never sure thinks to its own end; thinking that ends by itself is not touched; an engine error is raised to the client, never hidden.
"""
import argparse, http.client, http.server, json, time, urllib.parse
from dataclasses import dataclass


@dataclass(frozen=True)
class Family:
    """Intent: how a model family writes a chat. Constraints: turn has {role} and {content}; the prompt ends inside the thinking. Boundary conditions: a system message without its own form goes in front of the first user text."""
    user: str
    assistant: str
    think_begin: str
    think_end: str
    system: str = ''
    settings: str = ''
    probe: str = '\n\n**Final Answer:** \\boxed'  # without the brace: '{D' is one token in many vocabularies, after a lone '{' the model is unsure


FAMILIES = {
    'chatml': Family('<|im_start|>user\n{}<|im_end|>\n', '{}<|im_end|>\n', '<|im_start|>assistant\n<think>\n', '\n</think>', '<|im_start|>system\n{}<|im_end|>\n'),
    'mistral': Family('[INST]{}[/INST]', '{}</s>', '[THINK]', '[/THINK]', '[SYSTEM_PROMPT]{}[/SYSTEM_PROMPT]', '[MODEL_SETTINGS]{{"reasoning_effort": "{}"}}[/MODEL_SETTINGS]'),
}


@dataclass(frozen=True)
class Rule:
    """Intent: when to stop. Constraints: probes every `every` tokens, up to `draws` per point (the first unequal draw ends the point), stop after `equal` equal draws in a row. Boundary conditions: every = 0 switches the probes off."""
    every: int = 256
    draws: int = 2
    equal: int = 5
    think_limit: int = 12000


class Streak:
    """Intent: count equal answers in a row. Constraints: an empty answer breaks the row. Boundary conditions: no answer yet gives a count of 0."""
    def __init__(self, equal):
        self._equal, self.answer, self.count = equal, '', 0

    def add(self, answer):
        """Intent: one more draw, true if it continues the row. Constraints: compares normalised text. Boundary conditions: see the class."""
        same = bool(answer) and normal(answer) == normal(self.answer)
        self.answer, self.count = answer, self.count + 1 if same else int(bool(answer))
        return same

    @property
    def sure(self):
        """Intent: true when the row is long enough. Constraints: none. Boundary conditions: none."""
        return self.count >= self._equal


def normal(text):
    """Intent: compare answers by content, not by layout. Constraints: formatting only, no maths. Boundary conditions: empty text stays empty."""
    for a, b in (('\\dfrac', '\\frac'), ('\\left', ''), ('\\right', ''), ('\\,', ''), ('\\!', ''), ('$', ''), (' ', '')):
        text = text.replace(a, b)
    return text.strip().rstrip('.')


def first_group(text):
    """Intent: the text inside the braces that the model writes after the probe. Constraints: braces inside the answer are balanced. Boundary conditions: no closing brace yet returns None; text that does not start with a brace returns ''."""
    text, depth = text.lstrip(), 0
    for i, c in enumerate(text):
        depth += (c == '{') - (c == '}')
        if depth == 0:
            return text[1:i].strip()
    return None


class Engine:
    """Intent: thin client of the completion route. Constraints: one open request at a time. Boundary conditions: an HTTP error raises RuntimeError with the text of the engine."""
    def __init__(self, url, model='', timeout=1800):
        u = urllib.parse.urlsplit(url); self._host, self._port, self._base, self._model, self._timeout = u.hostname, u.port or 80, u.path.rstrip('/'), model, timeout

    def stream(self, prompt, max_tokens, **sampling):
        """Intent: yield (text, finish reason or None, tokens or None). Constraints: closing the generator closes the connection, which stops the engine. Boundary conditions: keep-alive lines are skipped."""
        c = http.client.HTTPConnection(self._host, self._port, timeout=self._timeout)
        try:
            body = {'prompt': prompt, 'max_tokens': max_tokens, 'stream': True, 'stream_options': {'include_usage': True}, **sampling}
            if self._model: body['model'] = self._model
            c.request('POST', self._base + '/v1/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'}); r = c.getresponse()
            if r.status != 200:
                raise RuntimeError(f'engine answered {r.status}: {r.read(2000).decode("utf8", "replace")}')
            for line in r:
                line = line.decode('utf8').strip()
                if not line.startswith('data:') or line == 'data: [DONE]':
                    continue
                j = json.loads(line[5:]); choice = (j.get('choices') or [{}])[0]
                if j.get('error'):
                    raise RuntimeError(f'engine error: {j["error"]}')
                yield choice.get('text') or '', choice.get('finish_reason'), (j.get('usage') or {}).get('completion_tokens')
        finally:
            c.close()


def collect(stream):
    """Intent: a whole completion as (text, finish reason, tokens). Constraints: reads to the end. Boundary conditions: a stream without usage counts its pieces."""
    text, finish, tokens, pieces = '', None, None, 0
    for t, f, n in stream:
        text += t; pieces += bool(t); finish = f or finish; tokens = n if n is not None else tokens
    return text, finish, tokens if tokens is not None else pieces


def probe(engine, family, prompt, seed):
    """Intent: one sampled answer of a model that must answer now. Constraints: temperature 1 and no cut of the distribution, so equal draws mean confidence. Boundary conditions: no closed answer within 32 tokens returns ''."""
    text, s = '', engine.stream(prompt + family.think_end + family.probe, 32, temperature=1.0, top_p=1.0, min_p=0.0, seed=seed)
    try:
        for t, _, _ in s:
            text += t; a = first_group(text)
            if a is not None:
                return a
    finally:
        s.close()
    return ''


def solve(engine, family, prompt, rule, seed=1, answer_limit=1024, sampling=None, clock=time.time):
    """Intent: think, stop when sure, write the final text. Constraints: prompt ends inside the thinking; the final text comes from the same model and the thinking so far.
    Boundary conditions: the engine ends the thinking by the end tag, by its stop token or at the limit; each case goes to the final text at most once."""
    sampling, t0 = dict(sampling or {}), clock(); streak = Streak(rule.equal); think, used, n_probes, reason, probe_s, step = '', 0, 0, 'limit', 0.0, 0; rest = ''
    while used < rule.think_limit:
        size = min(rule.every or rule.think_limit, rule.think_limit - used); step += 1
        text, finish, n = collect(engine.stream(prompt + think, size, seed=seed * 1000 + step, **sampling)); used += n; think += text
        if family.think_end.strip() in think:
            think, _, rest = think.partition(family.think_end.strip()); think = think.rstrip('\n') if family.think_end.startswith('\n') else think
            reason = 'end'
            break
        if finish != 'length' or n == 0:
            reason = 'stop'
            break
        t = clock()
        for d in range(rule.draws if rule.every else 0):
            n_probes += 1
            if not streak.add(probe(engine, family, prompt + think, seed * 7919 + n_probes)) or streak.sure:
                break
        probe_s += clock() - t
        if streak.sure:
            reason = 'sure'
            break
    final = rest
    if not (reason == 'end' and finish != 'length'):
        more, finish, n = collect(engine.stream(prompt + think + family.think_end + (rest or '\n\n'), answer_limit, seed=seed * 1000, **sampling)); final += more; used += n
    return {'content': final.strip(), 'reasoning': think, 'finish': finish, 'reason': reason, 'tokens': used, 'probes': n_probes, 'probe_s': round(probe_s, 2), 's': round(clock() - t0, 2),
            'answer': streak.answer if streak.sure else ''}


def render(family, messages, effort=''):
    """Intent: chat messages as raw text that ends inside the thinking. Constraints: text parts only. Boundary conditions: pictures and tools raise ValueError; no user turn raises ValueError."""
    out, turns = '', ''
    for m in messages:
        c = m.get('content')
        c = c if isinstance(c, str) else ''.join(p['text'] if p.get('type') == 'text' else (_ for _ in ()).throw(ValueError('only text is supported')) for p in c or [])
        if m['role'] == 'system': out += family.system.format(c)
        elif m['role'] == 'user': turns += family.user.format(c)
        elif m['role'] == 'assistant': turns += family.assistant.format(c)
        else: raise ValueError(f'role {m["role"]} is not supported')
    if not turns: raise ValueError('no user turn')
    return out + (family.settings.format(effort or 'high') if family.settings else '') + turns + family.think_begin


def handler(engine, family, rule):
    """Intent: the HTTP side. Constraints: POST /v1/chat/completions only, not streamed. Boundary conditions: a bad request gives 400, an engine error 502, both with the reason."""
    class Handler(http.server.BaseHTTPRequestHandler):
        """Intent: one connection. Constraints: no state. Boundary conditions: see handler."""
        def _send(self, code, body):
            """Intent: a JSON answer. Constraints: none. Boundary conditions: none."""
            b = json.dumps(body).encode(); self.send_response(code); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

        def do_POST(self):
            """Intent: one chat request. Constraints: sampling settings go through to the engine. Boundary conditions: see handler."""
            if self.path.rstrip('/') != '/v1/chat/completions': return self._send(404, {'error': {'message': 'only /v1/chat/completions'}})
            try:
                q = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
                if q.get('stream') or q.get('tools'): raise ValueError('stream and tools are not supported')
                r = solve(engine, family, render(family, q['messages'], q.get('reasoning_effort', '')), rule, q.get('seed') or 1, q.get('max_tokens') or 1024, {k: q[k] for k in ('temperature', 'top_p', 'top_k', 'min_p') if k in q})
            except (ValueError, KeyError, TypeError) as e: return self._send(400, {'error': {'message': f'{type(e).__name__}: {e}'}})
            except (RuntimeError, OSError) as e: return self._send(502, {'error': {'message': str(e)}})
            self._send(200, {'object': 'chat.completion', 'choices': [{'index': 0, 'finish_reason': r['finish'], 'message': {'role': 'assistant', 'content': r['content'], 'reasoning_content': r['reasoning']}}],
                             'usage': {'completion_tokens': r['tokens']}, 'sure_stop': {k: r[k] for k in ('reason', 'answer', 'probes', 'probe_s', 's')}})
    return Handler


def main():
    """Intent: command line of the server. Constraints: listens on this computer only unless --host says otherwise. Boundary conditions: a busy port ends the program with its error."""
    a = argparse.ArgumentParser(description='Sure stop in front of an OpenAI-compatible engine'); a.add_argument('--engine', required=True); a.add_argument('--family', choices=FAMILIES, required=True); a.add_argument('--model', default='')
    a.add_argument('--host', default='127.0.0.1'); a.add_argument('--port', type=int, default=9000); d = Rule()
    for k in ('every', 'draws', 'equal', 'think_limit'): a.add_argument('--' + k.replace('_', '-'), type=int, default=getattr(d, k))
    a = a.parse_args(); rule = Rule(a.every, a.draws, a.equal, a.think_limit)
    http.server.ThreadingHTTPServer((a.host, a.port), handler(Engine(a.engine, a.model), FAMILIES[a.family], rule)).serve_forever()


if __name__ == '__main__':
    main()
