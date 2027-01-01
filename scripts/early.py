"""Intent: how early does a single chain know its answer, and what do exit rules for one chain gain? Tuning data only.
Constraints: offline; time is counted in tokens of the chain, a probe result arrives PROBE_LATENCY steps late; FINAL tokens of answer text follow the thinking in every mode.
  "overlap" writes the final text in a second stream while the thinking goes on, and it counts only if the answer at the end is the same.
Boundary conditions: chains without an end event are skipped; a rule that never fires runs to the end of the chain.
Usage: early.py <bank> <problems> [final tokens]
"""
import random, statistics as st, sys
from grade import same
from replay import PROBE_LATENCY, load

FINAL = int(sys.argv[3]) if len(sys.argv) > 3 else 350

def exit_at(chain, stable, p):
    """Intent: (tokens of thinking, answer) of the rule. Constraints: sees past probes only. Boundary conditions: no exit gives the end of the chain."""
    a, k = '', 0
    for n, x, q, end in chain:
        if end: return n, x
        k = k + 1 if x and x == a and q >= p else int(bool(x) and q >= p); a = x
        if k >= stable: return n + PROBE_LATENCY, x
    return chain[-1][0], chain[-1][1]

def overlap(chain, stable, p):
    """Intent: total tokens when the final text is written during the thinking. Constraints: a changed answer costs a new text. Boundary conditions: a text that is not ready at the end is finished then."""
    end, final = chain[-1][0], chain[-1][1]; n, x = exit_at(chain, stable, p)
    return max(end, n + FINAL) if x == final and n < end else end + FINAL

def main():
    """Intent: CLI entry. Constraints: see the header. Boundary conditions: see the header."""
    ok, gold, k = load(sys.argv[1], sys.argv[2]); ids = sorted(ok)
    mean = lambda f: st.mean(st.mean(f(c, i) for c in ok[i]) for i in ids)
    base, acc = mean(lambda c, i: c[-1][0] + FINAL), mean(lambda c, i: same(c[-1][1], gold[i]))
    print(f'{len(ids)} problems, {k} chains; thinking {base-FINAL:.0f} tokens, accuracy {100*acc:.1f}%')
    def known(c, i):
        """Intent: tokens until the final answer appears and stays. Constraints: looks ahead, a bound and not a rule. Boundary conditions: without probes it is the end."""
        n = c[-1][0]
        for e in reversed(c[:-1]):
            if e[1] != c[-1][1]: break
            n = e[0]
        return n
    print(f'final answer known after {mean(known):.0f} tokens; best possible speedup {base/mean(lambda c, i: min(known(c, i) + PROBE_LATENCY, c[-1][0]) + FINAL):.2f}x')
    print(f'overlap with a perfect rule: {base/mean(lambda c, i: max(c[-1][0], min(known(c, i) + PROBE_LATENCY, c[-1][0]) + FINAL)):.2f}x')
    B = [random.Random(z).choices(ids, k=len(ids)) for z in range(2000)]
    for s in (1, 2, 3, 4):
        for p in (.5, .8, .9, .95, .99):
            t = {i: st.mean(exit_at(c, s, p)[0] + FINAL for c in ok[i]) for i in ids}; g = {i: st.mean(same(exit_at(c, s, p)[1], gold[i]) - same(c[-1][1], gold[i]) for c in ok[i]) for i in ids}
            b = {i: st.mean(c[-1][0] + FINAL for c in ok[i]) for i in ids}; q = sorted(st.mean(g[i] for i in x) for x in B)
            print(f'stable {s} p {p:4.2f}: exit {sum(b.values())/sum(t.values()):.2f}x  accuracy {100*st.mean(g.values()):+5.1f} [{100*q[50]:+.1f}, {100*q[1949]:+.1f}] | overlap only {base/mean(lambda c, i: overlap(c, s, p)):.2f}x')

if __name__ == '__main__': main()
