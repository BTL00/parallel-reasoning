"""Intent: render NPR benchmark questions (AIME25, MATH-500 level 5) with the NPR instruction and with a plain chat prompt.
Constraints: uses the files of the NPR repository, no downloads. Boundary conditions: re-run overwrites the outputs.
"""
import json
root = 'npr-src/evals/'
instr = open(root + 'prompts/npr.txt', encoding='utf8').read()
aime = [(f'aime25-{i}', r['question'], str(r['answer'])) for i, r in enumerate(json.load(open(root + 'datasets/benchmarks/AIME25/aime25.json', encoding='utf8')))]
math = [(f'math-{i}', r['problem'], r['answer']) for i, r in enumerate(json.load(open(root + 'datasets/benchmarks/MATH500/math500.json', encoding='utf8'))) if r['level'] == 5]
for name, rows in (('aime25', aime), ('math5', math[::3])):
    for kind, tail in (('npr', '\n\n' + instr), ('chat', '\n\nPlease reason step by step, and put your final answer within \\boxed{}.')):
        with open(f'data/{kind}-{name}.jsonl', 'w', encoding='utf8', newline='\n') as f:
            for i, q, a in rows:
                f.write(json.dumps({'id': i, 'prompt': f'<|im_start|>user\n{q}{tail}<|im_end|>\n<|im_start|>assistant\n', 'answer': a}, ensure_ascii=False) + '\n')
    print(name, len(rows))
