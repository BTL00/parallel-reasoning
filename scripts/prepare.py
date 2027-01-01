"""Intent: build JSONL problem sets with verifiable short answers, rendered with the chat template of a GGUF model.
Constraints: public datasets only; reads GGUF metadata, never weights; writes only the given output file.
Boundary conditions: an unknown set name raises KeyError; a re-run overwrites the output file.
"""
import argparse, json, struct
from datetime import datetime
import jinja2
from jinja2.ext import loopcontrols

FMT = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}

def gguf_template(path):
    """Intent: return tokenizer.chat_template. Constraints: sequential metadata read. Boundary conditions: missing key raises ValueError."""
    with open(path, 'rb') as f:
        f.read(8); _, nk = struct.unpack('<QQ', f.read(16))
        def text():
            n, = struct.unpack('<Q', f.read(8)); return f.read(n).decode('utf8', 'replace')
        def val(t):
            if t == 8: return text()
            if t == 9:
                et, n = struct.unpack('<IQ', f.read(12))
                if et == 8:
                    for _ in range(n): text()
                else: f.seek(n * struct.calcsize('<' + FMT[et]), 1)
                return None
            return struct.unpack('<' + FMT[t], f.read(struct.calcsize('<' + FMT[t])))[0]
        for _ in range(nk):
            k = text(); t, = struct.unpack('<I', f.read(4)); v = val(t)
            if k == 'tokenizer.chat_template': return v
    raise ValueError('no chat template')

def load(name):
    """Intent: return (id, question, answer) rows. Constraints: Hugging Face public sets. Boundary conditions: unknown name raises KeyError."""
    from datasets import load_dataset
    if name.startswith('aime_'):
        d = load_dataset('MathArena/' + name, split='train')
        return [(f"{name}-{r['problem_idx']}", r['problem'], str(r['answer'])) for r in d]
    if name == 'math5':
        d = load_dataset('HuggingFaceH4/MATH-500', split='test')
        return [(r['unique_id'], r['problem'], r['answer']) for r in d if r['level'] == 5]
    raise KeyError(name)

def main():
    """Intent: CLI entry. Constraints: extra template variables come as JSON. Boundary conditions: limit 0 means all rows."""
    a = argparse.ArgumentParser()
    a.add_argument('--gguf', required=True); a.add_argument('--set', required=True); a.add_argument('--out', required=True)
    a.add_argument('--limit', type=int, default=0); a.add_argument('--vars', default='{}'); a.add_argument('--suffix', default='')
    a = a.parse_args()
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.globals['strftime_now'] = lambda f: datetime(2026, 12, 30).strftime(f)
    env.globals['raise_exception'] = lambda m: (_ for _ in ()).throw(ValueError(m))
    env.filters['tojson'] = lambda x, **k: json.dumps(x, ensure_ascii=False)
    t = env.from_string(gguf_template(a.gguf).replace('{%- generation %}', '').replace('{%- endgeneration %}', ''))
    rows = [r for n in a.set.split(',') for r in load(n)]
    if a.limit: rows = rows[::max(1, len(rows) // a.limit)][:a.limit]
    with open(a.out, 'w', encoding='utf8', newline='\n') as f:
        for i, q, ans in rows:
            msg = [{'role': 'user', 'content': q + '\n\nPlease reason step by step, and put your final answer within \\boxed{}.'}]
            p = t.render(messages=msg, add_generation_prompt=True, bos_token='', eos_token='', **json.loads(a.vars)) + a.suffix
            f.write(json.dumps({'id': i, 'prompt': p, 'answer': ans}, ensure_ascii=False) + '\n')
    print(len(rows), 'rows'); print(repr(p[-400:]))

if __name__ == '__main__':
    main()
