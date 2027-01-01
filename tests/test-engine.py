"""Intent: end-to-end checks of both engines with any small model, trained for fork-join or not (the fork is forced with "prefill").
Constraints: CPU only, greedy sampling, a few minutes with a 0.6B model. Rounding can flip a token in a different batch shape, so a mismatch is
  reported with its position and only a mismatch early in a text counts as a failure.
Boundary conditions: exits with 1 when a run fails, an answer is missing, or texts diverge within the first 80 characters after a join.
Usage: test-engine.py <folder with the executables> <model.gguf>
"""
import json, os, subprocess, sys, tempfile

BIN, MODEL = sys.argv[1], sys.argv[2]
TMP = tempfile.mkdtemp(); FAILED = []
TASKS = ['Name three uses of a brick.', 'Compare tea and coffee.', 'Why is the sky blue?']

def run(tool, name, rows, *args, old=''):
    """Intent: one engine run on rows. Constraints: greedy, CPU. Boundary conditions: `old` is put into the output file first; returns rc and parsed records."""
    src, dst = f'{TMP}/{name}.in', f'{TMP}/{name}.out'
    with open(src, 'w', encoding='utf8', newline='\n') as f: f.writelines(json.dumps(r) + '\n' for r in rows)
    with open(dst, 'w', encoding='utf8', newline='\n') as f: f.write(old)
    exe = os.path.join(BIN, 'llama-' + tool)
    p = '--fj' if tool == 'fork-join' else '--pr'
    r = subprocess.run([exe, '-m', MODEL, '--device', 'none', '-t', '6', '--temp', '0', p + '-in', src, p + '-out', dst, *map(str, args)], capture_output=True)
    out = []
    for l in open(dst, encoding='utf8'):
        try: out.append(json.loads(l))
        except ValueError: pass
    return r.returncode, out

def check(ok, what):
    """Intent: record one result. Constraints: prints always. Boundary conditions: failures are collected, the run goes on."""
    print('PASS' if ok else 'FAIL', what, flush=True); ok or FAILED.append(what)

def same(a, b):
    """Intent: compare two texts. Constraints: returns the first difference or -1. Boundary conditions: a prefix differs at its end."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), -1 if len(a) == len(b) else min(len(a), len(b)))

plan = '<guideline>\n' + ''.join(f'<plan>{i}: Point {i} of the answer.</plan>\n' for i in range(1, 6)) + '</guideline>'
rows = [{'id': i if i else 'zero', 'prompt': f'<|im_start|>user\n{t}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{plan}', 'prefill': plan} for i, t in enumerate(TASKS)]
base = ('-c', 8192, '--fj-limit', 500, '--fj-penalty', 1.0, '--fj-cut', 0)
_, ref = run('fork-join', 'serial', rows, '--fj-mode', 'serial', *base); ref = {str(r['id']): r for r in ref}
check(len(ref) == 3 and all(r['forks'] >= 1 for r in ref.values()), 'a prefilled plan forks at once')
for name, extra in {'5 branches': ('--fj-branches', 5), 'waves of 2': ('--fj-branches', 2), '3 lanes': ('--fj-lanes', 3, '--fj-branches', 3)}.items():
    rc, out = run('fork-join', 'p' + name.replace(' ', ''), rows, *base, *extra)
    d = {str(r['id']): same(r['text'], ref[str(r['id'])]['text']) for r in out}
    check(rc == 0 and len(d) == 3 and all(x < 0 or x > len(plan) + 80 for x in d.values()), f'{name}: same text as serial (first difference {d})')
for r in ref.values(): check(0 < r['critical'] <= r['tokens'], f"critical path {r['critical']} of {r['tokens']} tokens")
_, a = run('fork-join', 'rs', rows, '--fj-mode', 'serial', '--fj-refeed', *base); _, b = run('fork-join', 'rp', rows, '--fj-refeed', *base)
d = [same(x['text'], y['text']) for x, y in zip(sorted(a, key=lambda r: str(r['id'])), sorted(b, key=lambda r: str(r['id'])))]
check(len(d) == 3 and all(x < 0 or x > len(plan) + 80 for x in d), f'refeed join: serial and parallel agree (first difference {d})')
rc, out = run('fork-join', 'ctx', rows, '--fj-lanes', 3, '-c', 512, '--fj-limit', 500)
check(rc == 0 and len(out) == 3 and any(r['reason'] == 'context' for r in out), f"full context ends single requests ({[r['reason'] for r in out]})")
rc, out = run('fork-join', 'resume', rows[:2], *base, old='{"id": "zero", "tex')
check(rc == 0 and len(out) == 2, 'resume after a cut-off line keeps every new record')
q = [{'id': f'q{i}', 'prompt': f'<|im_start|>user\nWhat is {i + 3} times 7?<|im_end|>\n<|im_start|>assistant\n<think>\n'} for i in range(3)]
q[1]['prompt'] = q[1]['prompt'].replace('What', 'Ignore this. ' * 500 + 'What')
for seed in (1, 2, 3):
    rc, out = run('parallel-reasoning', f'bank{seed}', q, '-c', 24000, '-b', 1024, '-np', 12, '--pr-chains', 4, '--pr-probes', 8, '--pr-every', 16, '--pr-limit', 17 + seed, '--temp', 0.8, '--seed', seed)
    last, bad = {}, 0
    for r in out:
        if r['type'] == 'done': continue
        k = (r['id'], r['chain']); bad += r['chain'] < 0 or r['n'] < last.get(k, 0); last[k] = r['n']
    check(rc == 0 and sum(r['type'] == 'done' for r in out) == 3 and not bad, f'short chains with many probes, seed {seed}: 3 problems done, no stray probe')
rc, out = run('parallel-reasoning', 'race', q, '-c', 24000, '-np', 8, '--pr-chains', 4, '--pr-probes', 4, '--pr-every', 64, '--pr-limit', 600, '--pr-race', '--temp', 0.8, '--seed', 1)
done = {r['id']: (r['answer'], r['reason']) for r in out if r['type'] == 'done'}
check(rc == 0 and len(done) == 3, f'race: {done}')
sys.exit(1 if FAILED else 0)
