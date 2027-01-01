"""Intent: the control for the splitting prompt: same problems, usual instruction, thinking closed at once.
Constraints: ids and answers unchanged. Boundary conditions: a prompt without an open think tag raises ValueError.
"""
import json, sys
with open(sys.argv[2], 'w', encoding='utf8', newline='\n') as f:
    for l in open(sys.argv[1], encoding='utf8'):
        r = json.loads(l)
        if not r['prompt'].endswith('<think>\n'): raise ValueError(r['id'])
        r['prompt'] += '\n</think>\n\n'; f.write(json.dumps(r, ensure_ascii=False) + '\n')
