#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "Usage: $0 DATA_ROOT BASELINE_RUNS_ROOT V5_ROOT OUT_ROOT"
  echo "V5_ROOT may be '-' when no previous checkpoints are available."
  exit 2
fi

DATA_ROOT="$1"
BASELINE_ROOT="$2"
V5_ROOT="$3"
OUT_ROOT="$4"

SEEDS=${SEEDS:-"42 43 44 45 46"}
SNR_LIST=${SNR_LIST:-"0 5 10 15 20"}
MAX_EPOCHS=${MAX_EPOCHS:-80}
MIN_EPOCHS=${MIN_EPOCHS:-50}
EARLY_STOPPING_PATIENCE=${EARLY_STOPPING_PATIENCE:-10}
MIN_RELATIVE_IMPROVEMENT=${MIN_RELATIVE_IMPROVEMENT:-1e-4}
CONVERGENCE_WINDOW=${CONVERGENCE_WINDOW:-5}
CONVERGENCE_TOLERANCE=${CONVERGENCE_TOLERANCE:-1e-3}
BATCH_SIZE=${BATCH_SIZE:-128}
NUM_WORKERS=${NUM_WORKERS:-0}
CORRECTOR_D_MODEL=${CORRECTOR_D_MODEL:-64}
CORRECTOR_LAYERS=${CORRECTOR_LAYERS:-1}
CORRECTOR_HEADS=${CORRECTOR_HEADS:-4}
CORRECTOR_FF_DIM=${CORRECTOR_FF_DIM:-256}
PROFILE_WARMUP=${PROFILE_WARMUP:-30}
PROFILE_REPEATS=${PROFILE_REPEATS:-200}
FORCE_EVALUATION=${FORCE_EVALUATION:-1}
PACKAGE_RESULTS=${PACKAGE_RESULTS:-1}
INCLUDE_PREDICTIONS_IN_PACKAGE=${INCLUDE_PREDICTIONS_IN_PACKAGE:-0}

mkdir -p "$OUT_ROOT"

find_backbone() {
  local seed="$1"
  local root="$BASELINE_ROOT/baseline_Rayleigh_seed${seed}"
  for name in best_model.pt best.pt best_checkpoint.pt checkpoint_best.pt; do
    if [[ -f "$root/$name" ]]; then
      echo "$root/$name"
      return 0
    fi
  done
  echo "[ERROR] Missing baseline checkpoint under $root" >&2
  return 1
}

find_previous_checkpoint() {
  local variant="$1"
  local seed="$2"
  if [[ "$V5_ROOT" == "-" || ! -d "$V5_ROOT" ]]; then
    return 1
  fi
  local root="$V5_ROOT/${variant}_Rayleigh_seed${seed}"
  for name in checkpoint_last.pt best_corrector.pt; do
    if [[ -f "$root/$name" ]]; then
      echo "$root/$name"
      return 0
    fi
  done
  return 1
}

copy_v5_history_if_compatible() {
  local variant="$1"
  local seed="$2"
  local previous_checkpoint="$3"
  local run_dir="$4"
  local previous_dir="$V5_ROOT/${variant}_Rayleigh_seed${seed}"
  # Preserve the old history separately because v6 adds convergence columns.
  if [[ -f "$previous_dir/train_history.csv" && ! -f "$run_dir/train_history_v5.csv" ]]; then
    cp "$previous_dir/train_history.csv" "$run_dir/train_history_v5.csv"
  fi
  if [[ -f "$previous_dir/split_manifest.json" && ! -f "$run_dir/split_manifest_v5.json" ]]; then
    cp "$previous_dir/split_manifest.json" "$run_dir/split_manifest_v5.json"
  fi
  # Keep the true v5 best state when available; checkpoint_last is used only
  # to continue optimizer state and epoch count.
  if [[ -f "$previous_dir/best_corrector.pt" && ! -f "$run_dir/best_corrector.pt" ]]; then
    cp "$previous_dir/best_corrector.pt" "$run_dir/best_corrector.pt"
  fi
}

SELECT_DIR="$OUT_ROOT/protocol_selection"
mkdir -p "$SELECT_DIR"

# Reuse the validation-only v5 threshold/temperature when available. The method
# has been simplified to confidence_gate_only, but the selected values remain
# validation-derived and are unchanged by test results.
if [[ ! -f "$SELECT_DIR/protocol_config.json" ]]; then
  if [[ "$V5_ROOT" != "-" && -f "$V5_ROOT/protocol_selection/protocol_config.json" ]]; then
    python - "$V5_ROOT/protocol_selection/protocol_config.json" "$SELECT_DIR/protocol_config.json" <<'PY'
import json, sys
src, dst = sys.argv[1:]
with open(src, 'r', encoding='utf-8') as f:
    x = json.load(f)
y = {
    "selection_split": x.get("selection_split", "validation"),
    "selection_seed": x.get("selection_seed", 33000),
    "proposed_variant": "confidence_gate_only",
    "confidence_temperature": float(x["confidence_temperature"]),
    "confidence_threshold": float(x["confidence_threshold"]),
    "random_control": "exact_per_sentence_rate_matching",
    "source_protocol_config": src,
    "selected_validation_exact_match": x.get("selected_validation_exact_match"),
    "selected_validation_net_correction_rate": x.get("selected_validation_net_correction_rate"),
}
with open(dst, 'w', encoding='utf-8') as f:
    json.dump(y, f, indent=2)
print(json.dumps(y, indent=2))
PY
    cp "$V5_ROOT/protocol_selection/temperature_sweep.csv" "$SELECT_DIR/" 2>/dev/null || true
    cp "$V5_ROOT/protocol_selection/threshold_sweep.csv" "$SELECT_DIR/" 2>/dev/null || true
  else
    DEV_SEED=42
    DEV_BACKBONE=$(find_backbone "$DEV_SEED")
    PROVISIONAL_DIR="$SELECT_DIR/provisional_confidence_gate_only_seed${DEV_SEED}"
    previous=""
    previous=$(find_previous_checkpoint confidence_gate_only "$DEV_SEED" || true)
    provisional_resume=()
    if [[ -n "$previous" ]]; then
      provisional_resume=(--resume-checkpoint "$previous")
    fi
    python scripts/receiver_correction/train_corrector.py \
      --data-root "$DATA_ROOT" \
      --backbone-checkpoint "$DEV_BACKBONE" \
      --out-dir "$PROVISIONAL_DIR" \
      --variant confidence_gate_only \
      --seed "$DEV_SEED" \
      --max-epochs 20 --min-epochs 15 \
      --early-stopping-patience 5 \
      --batch-size "$BATCH_SIZE" \
      --num-workers "$NUM_WORKERS" \
      --corrector-d-model "$CORRECTOR_D_MODEL" \
      --corrector-layers "$CORRECTOR_LAYERS" \
      --corrector-heads "$CORRECTOR_HEADS" \
      --corrector-ff-dim "$CORRECTOR_FF_DIM" \
      "${provisional_resume[@]}"
    python scripts/receiver_correction/select_protocol_config.py \
      --data-root "$DATA_ROOT" \
      --backbone-checkpoint "$DEV_BACKBONE" \
      --provisional-corrector "$PROVISIONAL_DIR/best_corrector.pt" \
      --out-dir "$SELECT_DIR" \
      --batch-size "$BATCH_SIZE" \
      --num-workers "$NUM_WORKERS" \
      --snr-list $SNR_LIST
  fi
fi

read -r THRESHOLD TEMPERATURE < <(python - "$SELECT_DIR/protocol_config.json" <<'PY'
import json, sys
with open(sys.argv[1], 'r', encoding='utf-8') as f:
    x=json.load(f)
print(x['confidence_threshold'], x['confidence_temperature'])
PY
)
echo "[CONFIG] proposed=confidence_gate_only threshold=$THRESHOLD temperature=$TEMPERATURE"

VARIANTS="confidence_gate_only always_on_control rate_matched_random_control"
for seed in $SEEDS; do
  backbone=$(find_backbone "$seed")
  for variant in $VARIANTS; do
    run_dir="$OUT_ROOT/${variant}_Rayleigh_seed${seed}"
    mkdir -p "$run_dir"
    resume_args=()
    if [[ ! -f "$run_dir/checkpoint_last.pt" && "$variant" != "rate_matched_random_control" ]]; then
      previous=$(find_previous_checkpoint "$variant" "$seed" || true)
      if [[ -n "$previous" ]]; then
        echo "[CONTINUE] $variant seed=$seed from $previous"
        copy_v5_history_if_compatible "$variant" "$seed" "$previous" "$run_dir"
        resume_args=(--resume-checkpoint "$previous")
      else
        echo "[RETRAIN] No v5 checkpoint for $variant seed=$seed; training from initialization."
      fi
    fi
    python scripts/receiver_correction/train_corrector.py \
      --data-root "$DATA_ROOT" \
      --backbone-checkpoint "$backbone" \
      --out-dir "$run_dir" \
      --variant "$variant" \
      --seed "$seed" \
      --max-epochs "$MAX_EPOCHS" \
      --min-epochs "$MIN_EPOCHS" \
      --early-stopping-patience "$EARLY_STOPPING_PATIENCE" \
      --min-relative-improvement "$MIN_RELATIVE_IMPROVEMENT" \
      --convergence-window "$CONVERGENCE_WINDOW" \
      --convergence-tolerance "$CONVERGENCE_TOLERANCE" \
      --batch-size "$BATCH_SIZE" \
      --num-workers "$NUM_WORKERS" \
      --corrector-d-model "$CORRECTOR_D_MODEL" \
      --corrector-layers "$CORRECTOR_LAYERS" \
      --corrector-heads "$CORRECTOR_HEADS" \
      --corrector-ff-dim "$CORRECTOR_FF_DIM" \
      --confidence-threshold "$THRESHOLD" \
      --temperature "$TEMPERATURE" \
      "${resume_args[@]}"
  done
done

for seed in $SEEDS; do
  backbone=$(find_backbone "$seed")
  baseline_eval="$OUT_ROOT/baseline_Rayleigh_seed${seed}/evaluation"
  if [[ "$FORCE_EVALUATION" == "1" ]]; then rm -rf "$baseline_eval"; fi
  if [[ ! -f "$baseline_eval/evaluation.json" ]]; then
    python scripts/receiver_correction/evaluate_corrector.py \
      --data-root "$DATA_ROOT" \
      --backbone-checkpoint "$backbone" \
      --variant baseline \
      --out-dir "$baseline_eval" \
      --seed "$seed" \
      --snr-list $SNR_LIST \
      --batch-size "$BATCH_SIZE" \
      --num-workers "$NUM_WORKERS" \
      --protocol-config "$SELECT_DIR/protocol_config.json"
  fi

  for variant in $VARIANTS; do
    eval_dir="$OUT_ROOT/${variant}_Rayleigh_seed${seed}/evaluation"
    if [[ "$FORCE_EVALUATION" == "1" ]]; then rm -rf "$eval_dir"; fi
    if [[ ! -f "$eval_dir/evaluation.json" ]]; then
      python scripts/receiver_correction/evaluate_corrector.py \
        --data-root "$DATA_ROOT" \
        --backbone-checkpoint "$backbone" \
        --corrector-checkpoint "$OUT_ROOT/${variant}_Rayleigh_seed${seed}/best_corrector.pt" \
        --variant "$variant" \
        --out-dir "$eval_dir" \
        --seed "$seed" \
        --snr-list $SNR_LIST \
        --batch-size "$BATCH_SIZE" \
        --num-workers "$NUM_WORKERS" \
        --protocol-config "$SELECT_DIR/protocol_config.json"
    fi
  done
done

DEV_SEED=42
DEV_BACKBONE=$(find_backbone "$DEV_SEED")
PROFILE_ROOT="$OUT_ROOT/complexity"
rm -rf "$PROFILE_ROOT"
mkdir -p "$PROFILE_ROOT"
for variant in baseline $VARIANTS; do
  out_json="$PROFILE_ROOT/$variant/complexity.json"
  mkdir -p "$(dirname "$out_json")"
  extra=()
  if [[ "$variant" != "baseline" ]]; then
    extra=(--corrector-checkpoint "$OUT_ROOT/${variant}_Rayleigh_seed${DEV_SEED}/best_corrector.pt")
  fi
  python scripts/receiver_correction/profile_complexity.py \
    --data-root "$DATA_ROOT" \
    --backbone-checkpoint "$DEV_BACKBONE" \
    "${extra[@]}" \
    --variant "$variant" \
    --out-json "$out_json" \
    --protocol-config "$SELECT_DIR/protocol_config.json" \
    --warmup "$PROFILE_WARMUP" \
    --repeats "$PROFILE_REPEATS"
done

rm -rf "$OUT_ROOT/aggregate"
python scripts/receiver_correction/aggregate_claim.py \
  --input-root "$OUT_ROOT" \
  --complexity-root "$PROFILE_ROOT" \
  --out-dir "$OUT_ROOT/aggregate"

python scripts/receiver_correction/check_final_gates.py \
  --aggregate-dir "$OUT_ROOT/aggregate" || true

if [[ "$PACKAGE_RESULTS" == "1" ]]; then
  package_args=()
  if [[ "$INCLUDE_PREDICTIONS_IN_PACKAGE" == "1" ]]; then
    package_args=(--include-predictions)
  fi
  python scripts/receiver_correction/package_final_results.py \
    --input-root "$OUT_ROOT" \
    --out-zip "$OUT_ROOT/final_receiver_correction_v6_package.zip" \
    "${package_args[@]}"
fi

echo "[DONE] Inspect:"
echo "  $OUT_ROOT/aggregate/convergence_summary.csv"
echo "  $OUT_ROOT/aggregate/claim_gate.csv"
echo "  $OUT_ROOT/aggregate/claim_gate_by_metric.csv"
echo "  $OUT_ROOT/aggregate/complexity_tradeoff.json"
