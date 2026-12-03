#!/usr/bin/env bash
# Idempotent final R1 checks. Edit paths below once, then rerun after interruption.
set -u
CODE="$(cd "$(dirname "$0")" && pwd)"
RESULT_ROOT="${RESULT_ROOT:-runs/r1_finish}"
FINAL="$RESULT_ROOT/r1_final"
mkdir -p "$FINAL/awgn_audit" "$FINAL/rdeepsc" "$FINAL/aggregate"
python "$CODE/scripts/r1_final/audit_awgn_best_checkpoint.py" --stageb-root "$RESULT_ROOT/e3_stageB" --out-dir "$FINAL/awgn_audit" || exit 2
# R-DeepSC is intentionally provenance-gated. Set RDEEPSC_SOURCE and RDEEPSC_RUNNER to a verified implementation.
if [[ -n "${RDEEPSC_SOURCE:-}" && -n "${RDEEPSC_RUNNER:-}" ]]; then
 for S in 42 43 44 45 46; do
  python "$CODE/scripts/r1_final/rdeepsc_external_adapter.py" --source-root "$RDEEPSC_SOURCE" --runner "$RDEEPSC_RUNNER" --data-root "${DATA_ROOT:?set DATA_ROOT}" --out-dir "$FINAL/rdeepsc/seed$S" --seed "$S" --channel Rayleigh || true
 done
else
 mkdir -p "$FINAL/rdeepsc"; printf '{"state":"BLOCKED","reason":"Set RDEEPSC_SOURCE and RDEEPSC_RUNNER to a verified implementation; no surrogate is generated."}\n' > "$FINAL/rdeepsc/BLOCKED.json"
fi
python "$CODE/scripts/r1_final/aggregate_final.py" --rdeepsc-root "$FINAL/rdeepsc" --awgn-audit "$FINAL/awgn_audit/awgn_checkpoint_audit.json" --out-dir "$FINAL/aggregate"
cat "$FINAL/aggregate/final_gate.json"
