#!/usr/bin/env bash
set -euo pipefail
DATA_ROOT=${1:?DATA_ROOT}; BASELINE_ROOT=${2:?BASELINE_ROOT}; OUT=${3:-runs/r1_finish}
mkdir -p "$OUT"
python scripts/r1_finish/run_remaining_r1.py --data-root "$DATA_ROOT" --baseline-root "$BASELINE_ROOT" --out "$OUT" ${RDEEPSC_CMD:+--rdeepsc-cmd "$RDEEPSC_CMD"} ${FULL_SCPC_CMD:+--scpc-cmd "$FULL_SCPC_CMD"} ${E3_ALL_SEEDS:+--e3-all-seeds} || true
python scripts/r1_finish/aggregate_remaining.py "$OUT" --out "$OUT/aggregate" || true
python - <<PY
import json, pathlib
p=pathlib.Path('$OUT')/'completion_status.json'
print(p.read_text() if p.exists() else '{"state":"NO_STATUS"}')
PY
