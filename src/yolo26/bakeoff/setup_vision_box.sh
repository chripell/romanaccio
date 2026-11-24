#!/usr/bin/env bash
# Prepare the CUDA reference box for vision-model export and golden-data generation.
#
# Separate venv from the translation bake-off so installing torchvision/ultralytics cannot
# perturb the torch build that produced the recorded translation numbers.
#
#   ./setup_vision_box.sh                    # ~/vision-venv, cu130
#   ./setup_vision_box.sh --venv ~/other --cuda cu128
#
# Verified target: inukai@192.168.1.157 -- RTX 3090 (sm_86, 24 GB), driver 620.73.04, Arch,
# Python 3.14. cp314 CUDA wheels exist for torch 2.9+.
set -euo pipefail

VENV="$HOME/vision-venv"
CUDA="cu130"
PYTHON="python3"

while [ $# -gt 0 ]; do
    case "$1" in
        --venv)   VENV="$2"; shift 2 ;;
        --cuda)   CUDA="$2"; shift 2 ;;
        --python) PYTHON="$2"; shift 2 ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

command -v nvidia-smi >/dev/null || { echo "nvidia-smi missing -- is this the GPU box?" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if [ ! -x "$VENV/bin/python" ]; then
    echo "== creating venv: $VENV ($("$PYTHON" -V 2>&1)) =="
    "$PYTHON" -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

python -m pip install -q --upgrade pip
echo "== torch + torchvision ($CUDA) =="
python -m pip install -q torch torchvision --index-url "https://download.pytorch.org/whl/$CUDA"
echo "== ultralytics + onnx =="
python -m pip install -q ultralytics onnx onnxruntime opencv-python-headless pycocotools

python - <<'PY'
import sys, torch, torchvision, ultralytics, onnx
print(f"python       {sys.version.split()[0]}")
print(f"torch        {torch.__version__}")
print(f"torchvision  {torchvision.__version__}")
print(f"ultralytics  {ultralytics.__version__}")
print(f"onnx         {onnx.__version__}")
if not torch.cuda.is_available():
    raise SystemExit("FAIL: CUDA unavailable -- wrong wheel or driver mismatch")
print(f"device       {torch.cuda.get_device_name(0)}")
# Positive control: real arithmetic, not just the availability flag.
a = torch.randn(128, 128, dtype=torch.bfloat16)
err = ((a.cuda() @ a.cuda()).float().cpu() - (a.float() @ a.float())).abs().max().item()
if err > 1.0:
    raise SystemExit(f"FAIL: GPU matmul disagrees with CPU ({err:.4f})")
print(f"bf16 matmul  GPU vs CPU max abs err {err:.4f}  OK")
PY

echo "ready: source $VENV/bin/activate"
