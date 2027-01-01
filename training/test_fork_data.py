"""Intent: check the training sequence against the rules of the engine on a small trace. Usage: python test_fork_data.py. Constraints: no model needed, one id per character. Boundary conditions: malformed traces must give None."""
from fork_data import build, flat_text, split_trace, visible
T = 'ab<Parallel>\n<Outlines>\n<Trial>1: x</Trial>\n<Subtask>2: y</Subtask>\n</Outlines>\n<Thread>\n1: one</Thread><Thread>\n2: second</Thread>\n</Parallel>\nend'
enc = lambda t: [ord(c) for c in t]; text = lambda s, f=lambda i: True: ''.join(chr(c) for i, c in enumerate(s.ids) if f(i))
s = build('Q:', T, enc); m = visible(s)
assert text(s) == 'Q:ab<Parallel>\n<Outlines>\n<Trial>1: x</Trial>\n<Subtask>2: y</Subtask>\n</Outlines>\n<Thread>\n1: one\n</Thread>\n<Thread>\n2: second\n</Thread>\n</Parallel>\nend'
b1 = [i for i in range(len(s.ids)) if s.branch[i] == 1]; b2 = [i for i in range(len(s.ids)) if s.branch[i] == 2]; end = max(b2) + 1
assert s.pos[b1[0]] == s.pos[b2[0]] == b1[0] and s.pos[end] == max(s.pos[i] for i in b1 + b2) + 1
assert not m[b2][:, b1].any() and not m[b1][:, b2].any() and m[b2[-1], :b1[0]].all() and m[b2[-1], b2].all() and m[end, :end + 1].all() and not m[0, 1]
assert text(s, lambda i: not s.learn[i]) == 'Q:' + '\n<Thread>\n1:' + '\n<Thread>\n2:' + '\n'
f = build('Q:', T, enc, True); assert text(f) == 'Q:abone\nsecond\nend' and f.pos == list(range(len(f.ids))), text(f)
assert split_trace(T.replace('2: second', '3: second')) is None and split_trace(T.replace('</Parallel>', '')) is None and flat_text(T.replace('2: y', '9: y')) is None
assert build('Q:', 'plain', enc).pos == list(range(7)); print('ok')
