#!/usr/bin/env bash
# Intent: live single-user test of Nemotron Cascade 3: one plain chain, one chain that stops when sure (primary, settings fixed on Glimmer before this test), two chains where the first sure one wins (secondary).
# Usage: live-casc.sh [problems] [thinking limit] [output]   Constraints: GPU broker hold; one server for all modes, modes alternate per problem; no parameter was tuned on this model.
# Boundary conditions: finished rows are skipped on a re-run; a server that does not start within 180 s ends the script with its log.
cd "${ROOT:?project folder}"; N=${1:-30}; LIMIT=${2:-12000}; OUT=${3:-../out/live-casc-aime.jsonl}
bash lab/casc-server.sh & P=$!; trap 'kill $P' EXIT
for i in $(seq 90); do curl -sf http://127.0.0.1:8142/health > /dev/null && break; sleep 2; done
curl -sf http://127.0.0.1:8142/health > /dev/null || { tail -20 out/casc-server.log; exit 1; }
cd lab; PYTHONUTF8=1 ../.venv/Scripts/python.exe live.py 8142 ../data/smol-aime-live.jsonl $OUT $N $LIMIT '{"seq":null,"exit":{"n":1,"agree":1,"stable":2,"p_min":0.9,"probe_interval":128},"n2a1":{"n":2,"agree":1,"stable":2,"p_min":0.9,"probe_interval":128}}'; echo "live rc=$?"
