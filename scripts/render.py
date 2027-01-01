"""Intent: render the questions of a prompt file with the chat template of the model on a running llama-server, for the recording engine. Usage: render.py <port> <in.jsonl> <out.jsonl>
Constraints: only the prompt changes. Boundary conditions: a server error ends the script."""
import json, sys
from live import ask, question
port, src, dst = sys.argv[1:4]; out = []
for l in open(src, encoding='utf8'):
    r = json.loads(l); r['prompt'] = ask(port, {'messages': [{'role': 'user', 'content': question(r['prompt'])}]}, 'apply-template')['prompt']; out.append(json.dumps(r, ensure_ascii=False))
open(dst, 'w', encoding='utf8', newline='\n').write('\n'.join(out) + '\n'); print(len(out), repr(json.loads(out[0])['prompt'][-60:]))
