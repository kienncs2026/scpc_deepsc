#!/usr/bin/env bash
# R2 runner (Reviewer 3, round 2). Idempotent: rerun the same command after any interruption.
# Usage:  bash run_R2.sh <stage>      stage = cp0 | cp1 | cp2 | tier0 | tier0csi | tier3 | tier1 | tier2 | analyze | all0
#   all0 = cp0 -> cp1 -> cp2 -> tier0 -> analyze  (the decision-gate pass, about one GPU day)
set -u
CODE="$(cd "$(dirname "$0")" && pwd)"
PY="${R2_PYTHON:-python}"
export PYTHONUTF8=1
export R2_PATHS="${R2_PATHS:-$CODE/r2/paths.json}"
stage="${1:?stage required}"
shift || true

run_stage () {
  echo "[$(date -Is)] stage $1"
  "$PY" "$CODE/r2/run_suite.py" --stage "$1" --paths "$R2_PATHS" "${@:2}"
  rc=$?
  echo "[$(date -Is)] stage $1 exit=$rc"
  return $rc
}

if [[ "$stage" == "all0" ]]; then
  "$PY" -m pytest -q "$CODE/tests/test_r2_stats.py" "$CODE/tests/test_r2_patch.py" || { echo "unit tests failed"; exit 2; }
  for s in cp0 cp1 cp2 tier0 analyze; do run_stage "$s" || exit $?; done
  exit 0
fi
run_stage "$stage" "$@"
