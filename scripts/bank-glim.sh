#!/usr/bin/env bash
# Intent: chain bank of Glimmer 30B on 30 AIME problems (odd ones, for tuning only; the even ones stay for the live test) with a probe every 128 tokens.
# Usage (set ROOT and MODELS first): bank-glim.sh [chains per problem]
# Constraints: needs the GPU broker hold, one GPU process at a time; sampling as in live.py. Boundary conditions: re-run skips finished problems; the exit code of the engine is printed.
cd "${ROOT:?project folder}"; G=${MODELS:?folder with the Glimmer GGUF files}
E='<|eom|>'; P='<|eom|><|start|>assistant to=user<|message|>**Final Answer:** \\boxed{'
[ -f data/glim-aime-30.jsonl ] || .venv/Scripts/python.exe -c "
import json
r=[l for l in open('data/glim-aime.jsonl',encoding='utf8') if int(json.loads(l)['id'].rsplit('-',1)[1])%2]
open('data/glim-aime-30.jsonl','w',encoding='utf8',newline='\n').writelines(r); print(len(r),'problems')"
lcpp-b13680/build/bin/llama-parallel-reasoning.exe -m $G/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf -ngl 99 -c 131072 -b 2048 -ub 512 -fa on -ctk q8_0 -ctv q8_0 -np 16 --temp 0.8 --top-k 40 --top-p 0.95 --min-p 0.05 \
  --pr-in data/glim-aime-30.jsonl --pr-out out/bank-glim-aime-30.jsonl --pr-probes 4 --pr-chains ${1:-4} --pr-every 128 --pr-limit 12000 --pr-think-end "$E" --pr-probe "$P" > out/bank-glim-aime-30.log 2>&1; rc=$?
echo "$(date +%T) bank glim rc=$rc"
