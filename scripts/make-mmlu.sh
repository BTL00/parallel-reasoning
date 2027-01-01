#!/usr/bin/env bash
# Intent: write the MMLU-Pro question files of the measurements again, byte for byte, so that the reports in this folder can be repeated.
# Usage: make-mmlu.sh <test.parquet of TIGER-Lab/MMLU-Pro> <output folder>   Constraints: needs python with pandas and pyarrow; the seeds and the order matter, because each set excludes the earlier ones.
# Boundary conditions: a missing argument or a failed step ends the script; existing files are overwritten.
set -e; P=${1:?parquet file}; D=${2:?output folder}; mkdir -p "$D"; S=$(dirname "$0")/prepare_mmlu.py; export PYTHONUTF8=1; a=$D/mmlu-39.jsonl; b=$D/mmlu-tune-26.jsonl; c=$D/mmlu-test-39.jsonl; d=$D/mmlu-big-260.jsonl
${PYTHON:-python} "$S" "$P" "$a" 3 0
${PYTHON:-python} "$S" "$P" "$b" 2 1 "$a"
${PYTHON:-python} "$S" "$P" "$c" 3 2 "$a" "$b"
${PYTHON:-python} "$S" "$P" "$d" 20 3 "$a" "$b" "$c"
${PYTHON:-python} "$S" "$P" "$D/mmlu-confirm-260.jsonl" 20 20261231 "$a" "$b" "$c" "$d"
