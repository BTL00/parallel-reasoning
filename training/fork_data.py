"""Turn a reasoning trace with <Parallel> blocks into one training sequence with fork-join attention.

Intent: the model trains on exactly the token stream, positions and visibility that the fork-join engine produces, so no format error can come from the data.
Constraints: tags stay ordinary text, no new tokens, so a plain LoRA adapter is enough. Every branch starts at the position of the fork, sees the main thread
before the fork and itself, never a sibling; the main thread goes on after the longest branch and sees all branches (the zero-copy join of the engine).
Boundary conditions: nested, unbalanced or single-thread blocks make the whole trace unusable (None); a trace without a block is one plain segment.
"""
import re
from dataclasses import dataclass, field

BRANCH_BEGIN, BRANCH_END, JOIN_BEGIN = '\n<Thread>\n{}:', '</Thread>', '\n'
BLOCK = re.compile(r'<Parallel>\s*<Outlines>(.*?)</Outlines>(.*?)</Parallel>', re.S)
PLAN = re.compile(r'<(Trial|Subtask|Outline)>\s*(\d+)\s*:(.*?)</\1>', re.S)
THREAD = re.compile(r'<Thread>\s*(\d+)\s*:(.*?)</Thread>', re.S)


@dataclass
class Sequence:
    """Intent: one training sequence. Constraints: all lists have the same length; group 0 is the main thread, fork f and branch b give a unique (f, b). Boundary conditions: may be empty before segments are added."""
    ids: list = field(default_factory=list)
    pos: list = field(default_factory=list)
    fork: list = field(default_factory=list)
    branch: list = field(default_factory=list)
    learn: list = field(default_factory=list)

    def add(self, ids, start, fork, branch, learn):
        """Intent: append a segment. Constraints: positions run from start. Boundary conditions: an empty segment changes nothing. Returns the next position."""
        self.ids += ids; self.pos += range(start, start + len(ids))
        self.fork += [fork] * len(ids); self.branch += [branch] * len(ids); self.learn += [learn] * len(ids)
        return start + len(ids)


def split_trace(text):
    """Intent: [(main text up to </Outlines>, [(id, body)...])...] and the main text after the last block.
    Constraints: plan ids and thread ids must match one to one. Boundary conditions: anything else returns None."""
    forks, at = [], 0
    for m in BLOCK.finditer(text):
        plans, threads = PLAN.findall(m.group(1)), THREAD.findall(m.group(2))
        rest = THREAD.sub('', m.group(2)).strip()
        if len(plans) < 2 or [p[1] for p in plans] != [t[0] for t in threads] or rest or '<Parallel>' in m.group(1) + m.group(2):
            return None
        lines = ''.join(f'\n<{kind}>{i}: {goal.strip()}</{kind}>' for kind, i, goal in plans)
        forks.append((text[at:m.start()] + '<Parallel>\n<Outlines>' + lines + '\n</Outlines>', [(i, body) for i, body in threads]))
        at = m.end() - len('</Parallel>')
    tail = text[at:]
    if re.search(r'<Parallel>|</?Thread>|</?Outlines>', tail) or any(re.search(r'<Parallel>|</?Thread>', f[0][:f[0].rfind('<Parallel>')]) for f in forks):
        return None
    return forks, tail


def flat_text(text):
    """Intent: the same trace as one ordinary chain, for the control model. Constraints: only tags, plans and thread numbers go. Boundary conditions: an unusable trace returns None."""
    if split_trace(text) is None:
        return None
    return BLOCK.sub(lambda m: '\n'.join(b.strip() for _, b in THREAD.findall(m.group(2))), text)


def build(prompt, answer, encode, flat=False):
    """Intent: the training sequence of one example. Constraints: encode(text) -> ids without extra tokens; segments are encoded apart, as the engine does;
    the prompt and the text that the engine forces are not learned. Boundary conditions: an unusable trace returns None."""
    if flat:
        answer = flat_text(answer)
        parts = None if answer is None else ([], answer)
    else:
        parts = split_trace(answer)
    if parts is None:
        return None
    s = Sequence(); forks, tail = parts
    pos = s.add(encode(prompt), 0, 0, 0, False)
    for f, (main, branches) in enumerate(forks, 1):
        if f > 1:
            pos = s.add(encode(JOIN_BEGIN), pos, 0, 0, False)
        start = end = s.add(encode(main), pos, 0, 0, True)
        for b, (i, body) in enumerate(branches, 1):
            p = s.add(encode(BRANCH_BEGIN.format(i)), start, f, b, False)
            end = max(end, s.add(encode(body.rstrip() + '\n' + BRANCH_END), p, f, b, True))
        pos = end
    if forks:
        pos = s.add(encode(JOIN_BEGIN), pos, 0, 0, False)
    s.add(encode(tail), pos, 0, 0, True)
    return s


def visible(s):
    """Intent: boolean matrix, row token may look at column token. Constraints: causal; hidden only between two branches of the same fork. Boundary conditions: none, any sequence works."""
    import torch
    f, b = torch.tensor(s.fork), torch.tensor(s.branch); n = len(s.ids)
    hidden = (f[:, None] == f[None, :]) & (f[:, None] > 0) & (b[:, None] != b[None, :])
    return torch.tril(torch.ones(n, n, dtype=torch.bool)) & ~hidden
