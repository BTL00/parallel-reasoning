#!/usr/bin/env bash
# Intent: record full chains with probes on MMLU-Pro tuning questions with two probe texts: the default one and one that asks for the letter. Replay then shows what the probe text alone changes.
# Usage (set ROOT and MODELS first): bank-mmlu.sh <casc|glim> <default|letter> [chains per question]
# Constraints: GPU broker hold, one GPU process at a time; tuning questions only, never the test sets. Boundary conditions: the context must hold all chains at their limit, else the engine stops; finished questions are skipped on a re-run; an unknown model or text ends the script; the exit code of the engine is printed.
export MSYS2_ARG_CONV_EXCL="*" # Git Bash turns </think> into a path otherwise
cd "${ROOT:?project folder}"; W=${1:?model}; T=${2:?text}; K=${3:-4}
case $T in default) A='**Final Answer:** \\boxed{';; letter) A='**The letter of the correct option:** \\boxed{';; *) exit 2;; esac
case $W in
  casc) M=$MODELS/Nemotron-Labs-Cascade3-G3-Experts.gguf; E='</think>'; P="\\n</think>\\n\\n$A"; X="-ot token_embd.weight=CPU"; C=163840;;
  glim) M=$MODELS/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf; E='<|eom|>'; P="<|eom|><|start|>assistant to=user<|message|>$A"; X=; C=131072;;
  *) exit 2;;
esac
lcpp-b13680/build/bin/llama-parallel-reasoning.exe -m $M $X -ngl 99 -c $C -b 2048 -ub 512 -fa on -ctk q8_0 -ctv q8_0 -np 16 --temp 0.8 --top-k 20 --top-p 0.95 --min-p 0 \
  --pr-in data/mmlu-tune-26-$W.jsonl --pr-out out/bank-mmlu-$W-$T.jsonl --pr-probes 4 --pr-chains $K --pr-every 128 --pr-limit 12000 --pr-think-end "$E" --pr-probe "$P" >> out/bank-mmlu-$W-$T.log 2>&1; rc=$?
echo "$(date +%T) bank $W $T rc=$rc"
