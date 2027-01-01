"""Intent: show how a tokenizer splits \\boxed{X}, and how sure the model is after a probe that ends with the open brace against one that ends before it. Usage: boundary.py <port> [<bank.jsonl> <prompts.jsonl> <count> <text that closes the thinking>]
Constraints: greedy, no cache, finished chains only. Boundary conditions: without a bank only the token splits are printed; a cut-off last line is skipped."""
import json, math, sys
from live import ask
port = sys.argv[1]
for x in ('D', '42', '\\frac{1}{2}', '-3', 'x+1', '(2,3)'):
    print(x, [t['piece'] for t in ask(port, {'content': '**Final Answer:** \\boxed{' + x + '}', 'with_pieces': True}, 'tokenize')['tokens']][-7:])
if len(sys.argv) > 2:
    bank, src, n, close = sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5].encode().decode('unicode_escape')
    P = {j['id']: j['prompt'] for j in map(json.loads, open(src, encoding='utf8'))}
    for e in [j for j in map(json.loads, [l for l in open(bank, encoding='utf8') if l.endswith('}\n')]) if j['type'] == 'end'][:n]:
        print(e['id'], e['chain'], repr(e['text'][-40:]))
        for t in ('**Final Answer:** \\boxed{', '**Final Answer:** \\boxed', '\\boxed'):
            r = ask(port, {'prompt': P[e['id']] + e['text'] + close + t, 'n_predict': 12, 'temperature': 0, 'cache_prompt': False, 'n_probs': 2}, 'completion')
            print('  ', repr(t), [(q['token'], round(math.exp(q['logprob']), 3)) for q in r.get('completion_probabilities', [])][:4], r.get('error', ''))
