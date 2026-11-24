#!/usr/bin/env bash
# Reproduce the Phase A-1 translation bake-off end to end, on the GPU reference box.
#
# Prerequisite, on the DEV host (not here): bring up the board systems and the tunnel with
#   ./start_board_gateway.sh
# which starts the roma engines' OpenAI gateway and forwards it to this box's loopback:8000.
#
# Then, on the GPU box:
#   ./reproduce.sh
#
# Every artifact is produced by a kept script and records its own provenance:
#   setup_gpu_box.sh   -> venv + GPU smoke test        (setup.log)
#   fetch_flores.py    -> data + SHA-256 manifest      (~/data/flores200_manifest.json)
#   make_sample.py     -> deterministic spaced sample  (sample.jsonl, stride printed)
#   inspect_model.py   -> measured model facts         (model_facts.json)
#   run_bakeoff.py     -> scores + hypotheses + report (results/)
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-$HOME/git/translategemma-4b-it}"
DATA="${DATA:-$HOME/data}"
PAIRS="${PAIRS:-en-de en-fr en-zh en-cs}"
N="${N:-30}"
OUT="${OUT:-results}"
VENV="${VENV:-$HOME/bakeoff-venv}"

[ -d "$MODEL" ] || { echo "model not found: $MODEL (set MODEL=...)" >&2; exit 1; }

./setup_gpu_box.sh --venv "$VENV" 2>&1 | tee setup.log
PY="$VENV/bin/python"

echo "== data =="
"$PY" fetch_flores.py --dest "$DATA"
"$PY" make_sample.py --flores-dir "$DATA/flores200_dataset/devtest" \
    --pairs $PAIRS --n "$N" --out sample.jsonl

echo "== model facts =="
"$PY" inspect_model.py --model "$MODEL" --out model_facts.json

echo "== language coverage (accepted codes + per-script token cost) =="
"$PY" probe_language_coverage.py --model "$MODEL" \
    --flores-dir "$DATA/flores200_dataset/devtest" --out language_coverage.json

echo "== negative control (must pass before any real number is trusted) =="
"$PY" run_bakeoff.py --self-test

echo "== board reachability =="
curl -sf -m 10 http://127.0.0.1:8000/v1/models >/dev/null || {
    echo "board gateway unreachable on :8000 — run ./start_board_gateway.sh on the dev host" >&2
    exit 1; }

echo "== bake-off =="
"$PY" run_bakeoff.py --data sample.jsonl --systems systems.bakeoff.json \
    --out "$OUT" --device cuda --dtype bfloat16 --batch-size 8

echo
echo "done: $OUT/report.md, report.json, hypotheses.json"
