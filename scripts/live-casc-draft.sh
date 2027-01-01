#!/usr/bin/env bash
# Intent: live single-user test of Nemotron Cascade 3 with the DFlash2 drafter (3 tokens, chosen on tuning problems) alone and together with the sure stop; the plain baseline is the `seq` row of live-casc-aime.jsonl.
# Usage: live-casc-draft.sh [problems] [thinking limit] [output]   Constraints: GPU broker hold; same context, slots and sampling as the baseline run; after the test the plain mode is repeated on 6 problems to show drift between the two runs.
#   The server is serverbin6: v5 plus the seq_cp fix and drafting together with probes. The mode draft was measured before with serverbin, it does not use the changed code.
# Boundary conditions: finished rows are skipped on a re-run; a server that does not start within 180 s ends the script with its log.
cd "${ROOT:?project folder}"; N=${1:-30}; LIMIT=${2:-12000}; OUT=${3:-../out/live-casc-draft-aime.jsonl}; P=; trap '[ -n "$P" ] && kill $P' EXIT
export BIN=serverbin6
up() { # Intent: start the server with $1 draft tokens. Constraints: sets P. Boundary conditions: see the header.
  bash lab/casc-server.sh 8142 3 49152 0 $1 & P=$!; for i in $(seq 90); do curl -sf http://127.0.0.1:8142/health > /dev/null && return; sleep 2; done; tail -20 out/casc-server.log; exit 1; }
run() { (cd lab; PYTHONUTF8=1 ../.venv/Scripts/python.exe live.py 8142 ../data/smol-aime-live.jsonl $1 $2 $LIMIT "$3"; echo "live rc=$?"); } # Intent: one mode set. Constraints: args output, count, modes. Boundary conditions: rc is printed.
up 3; run $OUT $N '{"draft":null,"draft+exit":{"n":1,"agree":1,"stable":2,"p_min":0.9,"probe_interval":128}}'; kill $P; wait $P 2>/dev/null; P=; sleep 3
up 0; run ${OUT%.jsonl}-drift.jsonl 6 '{"seq":null}'
