#!/usr/bin/env bash
# Tạo venv cho R2.  Dùng:  bash tools/setup_env.sh [VENV_DIR] [TORCH_INDEX]
#   VENV_DIR     mặc định ./.venv
#   TORCH_INDEX  mặc định https://download.pytorch.org/whl/cu126  (bắt buộc cho GPU Volta, ví dụ Quadro GV100 / V100)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${1:-$HERE/.venv}"
INDEX="${2:-https://download.pytorch.org/whl/cu126}"
python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install torch==2.8.0 --index-url "$INDEX"
"$VENV/bin/pip" install -r "$HERE/requirements_r2.txt"
"$VENV/bin/python" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA không dùng được"
print("GPU", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0), "archs", torch.cuda.get_arch_list())
x = torch.randn(1000, 1000, device="cuda"); print("matmul on GPU OK:", bool((x @ x).sum().item() != 0))
PY
echo "Xong. export R2_PYTHON=$VENV/bin/python"
