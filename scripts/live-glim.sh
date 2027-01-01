#!/usr/bin/env bash
# Intent: live check of quorum together with a drafter: Glimmer 30B, plain sequential decoding against DFlash2 alone, one chain that stops when its probes are sure, and two chains that must agree. The rule was fixed on 2026-12-30 16:27 with 7 of the 30 tuning problems recorded.
# Usage (set ROOT and MODELS first): live-glim.sh [problems] [thinking limit] [output file] [block]
# Constraints: the test problems (even ones) are not in the tuning bank; the drafter is a start option, so the two servers take turns after every block of problems and drift hits all modes; GPU broker hold needed.
# Boundary conditions: finished rows are skipped on a re-run; a server that does not start within 180 s ends the script with its log.
cd "${ROOT:?project folder}"; N=${1:-30}; LIMIT=${2:-12000}; OUT=${3:-../out/live-glim-aime.jsonl}; BLOCK=${4:-5}; P=
trap '[ -n "$P" ] && kill $P' EXIT
for upto in $(seq $BLOCK $BLOCK $N); do
  for d in 7 0; do
    M='{"seq":null}'; [ $d = 7 ] && M='{"draft":null,"draft+exit":{"n":1,"agree":1,"stable":2,"p_min":0.9,"probe_interval":128},"draft+n2a2":{"n":2,"agree":2,"stable":2,"p_min":0.9,"probe_interval":128}}'
    bash lab/glim-server.sh $d & P=$!
    for i in $(seq 90); do curl -sf http://127.0.0.1:8142/health > /dev/null && break; sleep 2; done
    curl -sf http://127.0.0.1:8142/health > /dev/null || { tail -20 out/glim-server-d$d.log; exit 1; }
    (cd lab; PYTHONUTF8=1 ../.venv/Scripts/python.exe live.py 8142 ../data/smol-aime-live.jsonl $OUT $upto $LIMIT "$M")
    kill $P; wait $P 2>/dev/null; P=; sleep 3
  done
  echo "== $upto of $N problems done $(date +%H:%M)"
done
