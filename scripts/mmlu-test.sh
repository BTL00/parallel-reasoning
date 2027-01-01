#!/usr/bin/env bash
# Intent: live test of the corrected probe on 39 new MMLU-Pro questions (not used for tuning): plain, drafter, drafter with sure stop. The rule comes from the tuning questions and is fixed before this test starts.
# Usage (set ROOT and MODELS first): mmlu-test.sh <casc|glim> <p_min> <stable> [question set, default mmlu-test-39] [number of questions, default 39] [output name, default mmlu2]
# Constraints: GPU broker hold; serverbin7 (probe without the open brace); server settings as in the AIME tests. Boundary conditions: finished rows are skipped on a re-run; a server that does not start ends the script; an unknown model ends the script.
cd "${ROOT:?project folder}"; W=${1:?model}; export BIN=serverbin7; S=${4:-mmlu-test-39}; Q=${5:-39}; OUT=../out/live-$W-${6:-mmlu2}.jsonl; P=; trap '[ -n "$P" ] && kill $P' EXIT
E="{\"n\":1,\"agree\":1,\"stable\":${3:?stable},\"p_min\":${2:?p_min},\"probe_interval\":128}"; case $W in casc) N=3;; glim) N=7;; *) exit 2;; esac
for d in $N 0; do
  M='{"seq":null}'; [ $d != 0 ] && M="{\"draft\":null,\"draft+exit\":$E}"
  if [ $W = casc ]; then bash lab/casc-server.sh 8142 3 49152 0 $d & else bash lab/glim-server.sh $d & fi; P=$!
  for i in $(seq 90); do curl -sf http://127.0.0.1:8142/health > /dev/null && break; sleep 2; done; curl -sf http://127.0.0.1:8142/health > /dev/null || exit 1
  (cd lab; PYTHONUTF8=1 ../.venv/Scripts/python.exe live.py 8142 ../data/$S.jsonl $OUT $Q 12000 "$M"); rc=$?; echo "draft $d rc=$rc"; kill $P; wait $P 2>/dev/null; P=; sleep 3
done
