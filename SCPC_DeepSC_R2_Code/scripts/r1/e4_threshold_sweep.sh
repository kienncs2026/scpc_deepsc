#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 4 ]]; then echo "Usage: $0 DATA_ROOT BACKBONE_CHECKPOINT PROVISIONAL_CORRECTOR OUT_DIR"; exit 2; fi
DATA_ROOT=$1; BACKBONE=$2; CORR=$3; OUT=$4
python scripts/receiver_correction/select_protocol_config.py --data-root "$DATA_ROOT" --backbone-checkpoint "$BACKBONE" --provisional-corrector "$CORR" --out-dir "$OUT" --snr-list 0 5 10 15 20 --temperature-list 0.5 0.75 1.0 1.25 1.5 2.0 --threshold-list 0.50 0.60 0.70 0.80 0.85 0.90 0.95
