#!/usr/bin/env bash
# Prepare a CUDA reference box for HF model benchmarking. Idempotent; safe to re-run.
#
# Creates a user-owned virtualenv, installs torch + the HF/scoring stack, and proves the GPU
# actually computes (not merely that torch.cuda.is_available() is true). Downloads no models and
# touches nothing outside the venv, so it can be run on a shared machine without surprises.
#
#   ./setup_gpu_box.sh                          # ~/bakeoff-venv, cu130
#   ./setup_gpu_box.sh --venv ~/ref --cuda cu126 --python python3.12
#
# Verified target (2026-11-24): inukai@192.168.1.157 — RTX 3090 (sm_86, 24 GB), driver 620.73.04,
# Arch, Python 3.14.10. cp314 CUDA wheels exist for torch 2.9.0+; cu130 matches that driver.

set -euo pipefail

VENV="$HOME/bakeoff-venv"
CUDA="cu130"
PYTHON="python3"

while [ $# -gt 0 ]; do
    case "$1" in
        --venv)   VENV="$2"; shift 2 ;;
        --cuda)   CUDA="$2"; shift 2 ;;
        --python) PYTHON="$2"; shift 2 ;;
        -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

command -v "$PYTHON" >/dev/null || { echo "no such interpreter: $PYTHON" >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo "nvidia-smi missing — is this the GPU box?" >&2; exit 1; }

echo "== GPU =="
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv

if [ ! -x "$VENV/bin/python" ]; then
    echo "== creating venv: $VENV ($("$PYTHON" -V 2>&1)) =="
    "$PYTHON" -m venv "$VENV"
else
    echo "== reusing venv: $VENV =="
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

python -m pip install -q --upgrade pip
echo "== installing torch ($CUDA) =="
python -m pip install -q torch --index-url "https://download.pytorch.org/whl/$CUDA"
echo "== installing HF + scoring stack =="
python -m pip install -q transformers accelerate sacrebleu sentencepiece protobuf huggingface_hub

echo "== smoke test =="
python - <<'PY'
import sys, torch, transformers, sacrebleu
print(f"python       {sys.version.split()[0]}")
print(f"torch        {torch.__version__}")
print(f"transformers {transformers.__version__}")
print(f"sacrebleu    {sacrebleu.__version__}")
if not torch.cuda.is_available():
    raise SystemExit("FAIL: torch.cuda.is_available() is false — wrong wheel or driver mismatch")
print(f"device       {torch.cuda.get_device_name(0)} "
      f"(sm_{''.join(map(str, torch.cuda.get_device_capability(0)))}, "
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB)")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("FAIL: no bf16 — the reference must run unquantized")

# Positive control: the GPU must produce the same answer as the CPU. is_available() alone has
# passed on broken installs before, so compare real arithmetic rather than trust the flag.
torch.manual_seed(0)
a = torch.randn(256, 256, dtype=torch.bfloat16)
b = torch.randn(256, 256, dtype=torch.bfloat16)
gpu = (a.cuda() @ b.cuda()).float().cpu()
cpu = (a.float() @ b.float())
err = (gpu - cpu).abs().max().item()
if not torch.isfinite(gpu).all() or err > 1.0:
    raise SystemExit(f"FAIL: GPU matmul disagrees with CPU (max abs err {err:.4f})")
print(f"bf16 matmul  GPU vs CPU max abs err {err:.4f}  OK")
PY

cat <<EOF

== ready ==
  source "$VENV/bin/activate"

Keep the HF cache on disk, not /tmp (on the verified box /tmp is a 13 GB tmpfs):
  export HF_HOME="\$HOME/.cache/huggingface"
Gated models (Gemma) additionally need the licence accepted on HF and:
  export HF_TOKEN=hf_xxx

Optional, only for Japanese targets (sacrebleu's ja-mecab tokenizer):
  python -m pip install mecab-python3 unidic-lite && python -m unidic.download
EOF
