"""Intent: prompts that ask an untrained thinking model to split its reasoning into independent sub-tasks for the fork-join engine.
Constraints: takes the problems of an existing prompt file (same ids and answers), changes only the instruction and the start of the answer.
Boundary conditions: a row without the usual instruction raises ValueError; a re-run overwrites the output.
Usage: prepare_split.py <in.jsonl> <out.jsonl> <mode: think|direct> <limit>
"""
import json, sys

ASK = '\n\nPlease reason step by step, and put your final answer within \\boxed{}.'
SPLIT = r'''

Several copies of you can work at the same time. Use them to save time: split the work instead of doing it in one long line. Write your reasoning as rounds. Each round has exactly this form:

<guideline>
<plan>1: [one independent piece of work]</plan>
<plan>2: [another independent piece of work]</plan>
</guideline>
<step>
1: [the work of plan 1]
</step>
<step>
2: [the work of plan 2]
</step>
<takeaway>
[the results of the steps, and what is still missing]
</takeaway>

Rules:
- Use 2 to 5 plans in a round. All steps of a round are written at the same time by different copies, so a step cannot see the other steps of its round. It sees everything before the round.
- Plans must divide the work: separate cases, separate lemmas, separate terms, or an independent check of an earlier result. Do not give the same work to two plans, and do not let one plan need the result of another plan of the same round.
- A step does only its own piece, briefly, and ends with its result. It does not solve the whole problem.
- If something depends on earlier results, put it in the next round.
- When the takeaway settles the problem, stop the rounds and write the final answer within \boxed{}.'''

def main(src, dst, mode, limit):
    """Intent: rewrite the rows. Constraints: ChatML-like templates that end with an open think tag. Boundary conditions: limit 0 keeps all rows."""
    rows = [json.loads(l) for l in open(src, encoding='utf8')]
    with open(dst, 'w', encoding='utf8', newline='\n') as f:
        for r in rows[:limit or None]:
            if ASK not in r['prompt'] or not r['prompt'].endswith('<think>\n'): raise ValueError(r['id'])
            r['prefill'] = '<guideline>\n<plan>1:'
            r['prompt'] = r['prompt'].replace(ASK, SPLIT) + ('' if mode == 'think' else '\n</think>\n\n') + r['prefill']
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

if __name__ == '__main__': main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
