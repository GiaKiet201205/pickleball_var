#!/usr/bin/env bash
# Cài môi trường cho Linux / macOS:  bash setup.sh
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
if [ "$(uname)" = "Darwin" ]; then
  echo "[i] macOS: cài torch mặc định (hỗ trợ Apple MPS)"; pip install torch torchvision
elif command -v nvidia-smi >/dev/null 2>&1; then
  TAG="${TORCH_CUDA:-cu128}"; echo "[i] Thấy GPU NVIDIA: cài torch $TAG"
  pip install torch torchvision --index-url "https://download.pytorch.org/whl/$TAG"
else
  echo "[i] Không thấy GPU NVIDIA: cài torch bản CPU"
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi
pip install -r requirements.txt
python scripts/check_env.py
echo; echo "Xong. Kích hoạt: source .venv/bin/activate   |   Mở giao diện: bash run_app.sh"
