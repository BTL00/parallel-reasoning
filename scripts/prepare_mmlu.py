"""Intent: test problems outside maths: MMLU-Pro questions from each of the 13 subjects except maths, in the prompt file format of live.py.
Usage: prepare_mmlu.py <test.parquet> <out.jsonl> <questions per subject> <seed> [files with questions that must not be used again]
Constraints: the choice depends only on the seed and is made before any model sees the questions; the answer is one letter. Boundary conditions: questions with fewer than 4 options are not used; an existing output is overwritten."""
import json, random, sys
import pandas as pd
d = pd.read_parquet(sys.argv[1]); d = d[(d.category != 'math') & (d.options.map(len) >= 4)]; per, seed = int(sys.argv[3]), int(sys.argv[4]); rnd = random.Random(seed); rows = []
used = {json.loads(l)["id"] for f in sys.argv[5:] for l in open(f, encoding="utf8")}; d = d[~d.question_id.map(lambda i: f"mmlu-{i}").isin(used)]
for c in sorted(d.category.unique()):
    s = d[d.category == c]; rows += [s.iloc[i] for i in rnd.sample(range(len(s)), per)]
rnd.shuffle(rows)
with open(sys.argv[2], 'w', encoding='utf8', newline='\n') as f:
    for r in rows:
        q = f"{r.question}\n\n" + '\n'.join(f'{"ABCDEFGHIJ"[i]}. {o}' for i, o in enumerate(r.options)) + '\n\nGive the letter of the correct option within \\boxed{}.'
        f.write(json.dumps({'id': f'mmlu-{r.question_id}', 'subject': r.category, 'prompt': f'<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n', 'answer': r.answer}, ensure_ascii=False) + '\n')
print(len(rows), 'questions,', len({r.category for r in rows}), 'subjects')
