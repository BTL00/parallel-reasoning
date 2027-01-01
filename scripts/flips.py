"""Intent: list the questions of a live.py run where a mode and its reference differ in the answer, with subject and stop reason, to see if the early stop changes answers by itself or if the runs only differ by chance.
Usage: flips.py <live.jsonl> <questions.jsonl> <reference mode> <mode>
Constraints: read-only; only questions that have both modes. Boundary conditions: a missing subject is shown as '-'; no common question prints a zero count."""
import json, sys
live, src, a, b = sys.argv[1:5]; by = {}
sub = {j['id']: j.get('subject', '-') for j in map(json.loads, open(src, encoding='utf8'))}
for r in map(json.loads, open(live, encoding='utf8')): by.setdefault(r['id'], {})[r['mode']] = r
both = [(i, v) for i, v in by.items() if a in v and b in v]
print(len(both), 'questions with both modes')
for i, v in both:
    if v[a]['ok'] != v[b]['ok']:
        print(i, sub.get(i, '-'), 'gold', v[a]['gold'], '|', a, v[a]['answer'], v[a]['s'], 's |', b, v[b]['answer'], v[b]['s'], 's', (v[b]['info'] or {}).get('reason'))
