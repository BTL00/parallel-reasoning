#!/usr/bin/env bash
# Intent: live single-user test on maths of the recommended rule (p_min 0.99, stable 3) with the patch ported to llama.cpp b13876: plain, drafter, drafter with sure stop. It also shows that the ported patch works on the card.
# Usage (set ROOT and MODELS first): live-v8.sh <glim|casc> [problems] [block]; LIVE_SEED=<n> repeats the test with another sampling seed in its own file
# Constraints: GPU broker hold, serverbin8; the 30 AIME test problems, limit 12000, server settings and sampling of the earlier live tests; the servers with and without the drafter take turns after every block, so drift hits all modes.
# Boundary conditions: finished rows are skipped on a re-run; a server that does not start within 180 s ends the script with its log; an unknown model ends the script.
cd "${ROOT:?project folder}"; W=${1:?model}; N=${2:-30}; B=${3:-10}; export BIN=serverbin8; OUT=../out/live-$W-aime-v8${LIVE_SEED:+-seed$LIVE_SEED}.jsonl; P=; trap '[ -n "$P" ] && kill $P' EXIT
case $W in casc) D=3;; glim) D=7;; *) exit 2;; esac
for upto in $(seq $B $B $N); do for d in $D 0; do
  M='{"seq":null}'; [ $d != 0 ] && M='{"draft":null,"draft+exit":{"n":1,"agree":1,"stable":3,"p_min":0.99,"probe_interval":128}}'
  if [ $W = casc ]; then bash lab/casc-server.sh 8142 3 49152 0 $d & else bash lab/glim-server.sh $d & fi; P=$!
  for i in $(seq 90); do curl -sf http://127.0.0.1:8142/health > /dev/null && break; sleep 2; done; curl -sf http://127.0.0.1:8142/health > /dev/null || { tail -20 out/casc-server.log out/glim-server-d$d.log; exit 1; }
  (cd lab; PYTHONUTF8=1 ../.venv/Scripts/python.exe live.py 8142 ../data/smol-aime-live.jsonl $OUT $upto 12000 "$M"); rc=$?; kill $P; wait $P 2>/dev/null; P=; sleep 3; echo "$W draft $d upto $upto rc=$rc $(date +%H:%M)"
done; done
