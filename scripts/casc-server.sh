#!/usr/bin/env bash
# Intent: patched llama-server with Nemotron Cascade 3 30B-A3B for the single-user tests. Usage: casc-server.sh [port] [slots] [context] [MoE layers on the CPU] [draft tokens, 0 = no DFlash2 drafter] [drafter p_min]; BIN=folder of the server (default serverbin)
# Constraints: runs in the foreground, the caller stops it; needs the GPU broker hold; prompt cache and context checkpoints are off. Boundary conditions: a second start on the same port fails in llama-server.
cd "${ROOT:?project folder}"; D=
[ "${5:-0}" -gt 0 ] && D="-md $MODELS/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-Q4_K_M.gguf -ngld 99 --spec-type draft-dflash2 --spec-draft-n-max $5 --spec-draft-p-min ${6:-0}"
M=${MODELS:?folder with the GGUF files}/Nemotron-Labs-Cascade3-G3-Experts.gguf
exec ${BIN:-serverbin}/llama-server.exe -m $M $D -ngl 99 --n-cpu-moe ${4:-0} -ot token_embd.weight=CPU -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 --fit off --load-mode none \
  -c ${3:-49152} -kvu -np ${2:-3} -cram 0 -ctxcp 0 --jinja --host 127.0.0.1 --port ${1:-8142} > out/casc-server.log 2>&1
