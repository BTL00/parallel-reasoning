"""Intent: build test token trees and their attention masks and position ids.
Constraints: tags are existing single tokens of Qwen3 that stand in for the NPR tags, so that the original mv_utils.py can be applied.
Boundary conditions: segment lengths are at least 3, text is repeated when it is too short.
"""
import importlib.util
import os
import torch

MV = os.environ.get("NPR_REPO", "../npr-src") + "/npr-rl/verl/workers/actor/mv_utils.py"
PROXY = {
    "<guideline>": "<|fim_prefix|>", "</guideline>": "<|fim_middle|>", "<plan>": "<|fim_suffix|>", "</plan>": "<|fim_pad|>",
    "<step>": "<tool_call>", "</step>": "</tool_call>", "<takeaway>": "<tool_response>", "</takeaway>": "</tool_response>",
}
TEXTS = [
    "First, factor the quadratic x^2 - 5x + 6 as (x - 2)(x - 3), so the roots are 2 and 3. Their sum is 5 and their product is 6, which agrees with Vieta. ",
    "Alternatively, use the discriminant: b^2 - 4ac = 25 - 24 = 1, therefore x = (5 + 1) / 2 = 3 or x = (5 - 1) / 2 = 2. Both values are positive integers. ",
    "Check numerically. For x = 1 the value is 2, for x = 2 it is 0, for x = 4 it is 2 again, so the parabola is symmetric around 2.5 and has a minimum of -0.25. ",
    "Geometry view: a rectangle with perimeter 10 and area 6 has the sides 2 and 3, and this is the same system of equations as before. ",
]
CONT = "Comparing the results, all approaches give the same roots, 2 and 3. The final answer is therefore the larger root, which equals 3. We should also double check the sign. "


class ProxyTokenizer:
    """Intent: give mv_utils the ids of the stand-in tags. Constraints: only convert_tokens_to_ids is needed. Boundary conditions: other tokens pass through."""

    def __init__(self, tok):
        self._tok = tok

    def convert_tokens_to_ids(self, t):
        """Intent: map a tag to its id. Constraints: one string. Boundary conditions: an unknown tag raises."""
        i = self._tok.convert_tokens_to_ids(PROXY.get(t, t))
        assert isinstance(i, int), t
        return i


def fill(tok, text, n):
    """Intent: exactly n tokens of real text. Constraints: no special tokens. Boundary conditions: n = 0 gives []."""
    ids = tok(text * (n // 20 + 2), add_special_tokens=False).input_ids
    assert len(ids) >= n
    return ids[:n]


def make_trees(tok, newline=False):
    """Intent: the test trees as lists of (kind, tokens). Constraints: branch lengths include the tags; newline=True puts a private newline
    before <step>, as fork-join.cpp does. Boundary conditions: none, the trees are fixed."""
    p = ProxyTokenizer(tok)
    tag = p.convert_tokens_to_ids
    nl = tok("\n", add_special_tokens=False).input_ids
    head = tok("<|im_start|>user\nSolve x^2 - 5x + 6 = 0 and give the larger root.<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).input_ids

    def guide(n):
        return [tag("<guideline>")] + fill(tok, "1: factor the quadratic. 2: use the formula. 3: check numerically. ", n) + [tag("</guideline>")]

    def step(i, n):
        s = [tag("<step>")] + fill(tok, f"{i + 1}: " + TEXTS[i % 4], n - 2) + [tag("</step>")]
        return ("B", nl + s if newline else s)

    def take(n, tail=()):
        return ("M", [tag("<takeaway>")] + fill(tok, CONT, n) + [tag("</takeaway>")] + list(tail))

    return {
        "2 equal (40,40)": [("P", head + guide(20)), step(0, 40), step(1, 40), take(40)],
        "4 uneven (5,90,23,160)": [("P", head + guide(30)), step(0, 5), step(1, 90), step(2, 23), step(3, 160), take(40)],
        "2 blocks (30,55,12)+(70,9)": [("P", head + guide(25)), step(0, 30), step(1, 55), step(2, 12), take(20, guide(12)),
                                      step(3, 70), step(1, 9), take(40)],
    }


def mask_and_pos(segs):
    """Intent: independent construction of the fork-join mask (True = visible) and positions.
    Constraints: branches of one fork do not see each other, everything else is causal. Boundary conditions: a tree without B is plain causal."""
    n = sum(len(t) for _, t in segs)
    vis = torch.tril(torch.ones(n, n, dtype=torch.bool))
    pos, at, cur, group, longest = [], 0, 0, [], 0
    for kind, toks in segs:
        if kind == "B":
            for a, b in group:
                vis[at:at + len(toks), a:b] = False
            group.append((at, at + len(toks)))
            longest = max(longest, len(toks))
        else:
            cur += longest
            group, longest = [], 0
        pos += range(cur, cur + len(toks))
        at += len(toks)
        if kind != "B":
            cur += len(toks)
    return vis, torch.tensor(pos)


def reference(tok, segs):
    """Intent: mask and positions from the original NPR code. Constraints: loads mv_utils.py by path, unchanged.
    Boundary conditions: asserts that the original code accepts the sequence."""
    spec = importlib.util.spec_from_file_location("mv_utils", MV)
    mv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mv)
    ids = [t for _, s in segs for t in s]
    m, bad = mv.generate_parallel_attention_mask(ids, ProxyTokenizer(tok))
    p, bad2 = mv.generate_parallel_position_ids(ids, ProxyTokenizer(tok))
    assert not bad and not bad2
    return m == 0, p
