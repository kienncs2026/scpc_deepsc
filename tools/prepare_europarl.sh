#!/usr/bin/env bash
# Tải Europarl v7, chỉ giải nén phần tiếng Anh, tiền xử lý thành europarl/{train_data.pkl,test_data.pkl,vocab.json}.
# Dùng:  bash tools/prepare_europarl.sh DATA_ROOT [PYTHON]
#   DATA_ROOT  thư mục data (sẽ chứa europarl/), ví dụ /home/sudo_user/kiennt/deepsc/data
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="${1:?DATA_ROOT required}"; PY="${2:-${R2_PYTHON:-python3}}"
mkdir -p "$DATA/europarl"
cd "$DATA"
if [[ ! -f europarl.tgz ]]; then
  wget -c http://www.statmt.org/europarl/v7/europarl.tgz      # ~1,5 GB
fi
if [[ ! -d europarl/txt/en ]]; then
  tar -xzf europarl.tgz -C europarl txt/en                     # chỉ tiếng Anh (~363 MB), bỏ 20 ngôn ngữ khác (~5 GB)
fi
DEEPSC_DATA_DIR="$DATA/" "$PY" "$HERE/preprocess_text.py" \
  --input-data-dir europarl/txt/en \
  --output-train-dir europarl/train_data.pkl --output-test-dir europarl/test_data.pkl --output-vocab europarl/vocab.json
"$PY" - "$DATA" <<'PY'
import json, pickle, sys, os
r = os.path.join(sys.argv[1], "europarl")
v = json.load(open(os.path.join(r, "vocab.json")))["token_to_idx"]
tr = pickle.load(open(os.path.join(r, "train_data.pkl"), "rb")); te = pickle.load(open(os.path.join(r, "test_data.pkl"), "rb"))
print(f"train {len(tr)} | test {len(te)} | vocab {len(v)} | max len {max(map(len, tr + te))}")
print("Kỳ vọng: train 66125 | test 7347 | vocab 22234 | max len 31")
PY
sha256sum "$DATA/europarl/"{train_data.pkl,test_data.pkl,vocab.json}
