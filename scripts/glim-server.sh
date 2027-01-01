#!/usr/bin/env bash
# Intent: patched llama-server with Glimmer IQ3_XXS for the quorum tests, with or without its DFlash2 drafter.
# Usage (set ROOT and MODELS first): glim-server.sh <draft tokens, 0 = no drafter> [port] [slots] [context]; BIN=folder of the server (default serverbin)
# Constraints: runs in the foreground, the caller stops it; needs the GPU broker hold; prompt cache is off (it grows by about 150 MB per request).
# Boundary conditions: a missing first argument ends the script; a second start on the same port fails in llama-server.
cd "${ROOT:?project folder}"; G=${MODELS:?folder with the GGUF files}; N=${1:?draft tokens}; D=
[ "$N" -gt 0 ] && D="-md $G/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf -ngld 99 --spec-type draft-dflash2 --spec-draft-n-max $N"
exec ${BIN:-serverbin}/llama-server.exe -m $G/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf $D -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 --fit off \
  -c ${4:-98304} -kvu -np ${3:-5} -cram 0 -ctxcp 0 --jinja --host 127.0.0.1 --port ${2:-8142} > out/glim-server-d$N.log 2>&1
