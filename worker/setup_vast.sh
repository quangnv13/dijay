#!/usr/bin/env bash
set -euo pipefail

# Idempotent setup script for Vast.ai RTX 3090 (Ampere sm_86, CUDA 12.4, Python 3.11)
# Usage: bash worker/setup_vast.sh [--skip-warm]

SKIP_WARM="${DIJAY_SKIP_WARM:-0}"
for arg in "$@"; do
  if [[ "$arg" == "--skip-warm" ]]; then
    SKIP_WARM=1
  fi
done

VENV_DIR="${DIJAY_VENV_DIR:-/venv/dijay}"
WORKDIR="${DIJAY_VAST_WORKDIR:-/workspace/dijay_worker}"
MODELS_DIR="${DIJAY_MODELS_DIR:-/workspace/models}"
HF_HOME_DIR="${HF_HOME:-/workspace/.hf_home}"

export HF_HOME="$HF_HOME_DIR"
export DIJAY_MODELS_DIR="$MODELS_DIR"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"

mkdir -p "$WORKDIR" "$MODELS_DIR/apollo" "$MODELS_DIR/audio_separator" "$HF_HOME_DIR"

echo "[setup_vast] Checking GPU & disk..."
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader || true
df -h / "$WORKDIR" || true

# 1. Create Python 3.11 venv via uv
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "[setup_vast] Creating Python 3.11 venv at $VENV_DIR..."
  uv venv "$VENV_DIR" --python 3.11
fi
PY="$VENV_DIR/bin/python"

# Persist HF_HOME and DIJAY_MODELS_DIR in venv activate (idempotent)
ACTIVATE_SCRIPT="$VENV_DIR/bin/activate"
if [[ -f "$ACTIVATE_SCRIPT" ]] && ! grep -q "DIJAY_MODELS_DIR" "$ACTIVATE_SCRIPT"; then
  cat >> "$ACTIVATE_SCRIPT" << EOF

# dijay persistent model caches
export HF_HOME="\${HF_HOME:-$HF_HOME_DIR}"
export DIJAY_MODELS_DIR="\${DIJAY_MODELS_DIR:-$MODELS_DIR}"
EOF
fi

# 2. Core build + numeric pins (satisfies audio-separator>=0.49 & pyproject numpy<2.3)
echo "[setup_vast] Installing core numeric & build packages..."
uv pip install --python "$PY" \
  "numpy>=2.0,<2.3" "scipy>=1.13,<2.0" "cython>=0.29" setuptools wheel packaging

# 3. PyTorch 2.5.1 + CUDA 12.4 (matches natten 0.17.5+torch250cu124 & torch<2.6)
echo "[setup_vast] Installing torch==2.5.1+cu124 and torchaudio==2.5.1+cu124..."
uv pip install --python "$PY" \
  --index-url https://download.pytorch.org/whl/cu124 \
  "torch==2.5.1" "torchaudio==2.5.1"

# Pin torch/torchaudio/numpy in a constraints file under WORKDIR so subsequent installs never upgrade torch
CONSTRAINTS_FILE="$WORKDIR/.vast_pip_constraints.txt"
cat > "$CONSTRAINTS_FILE" << 'EOF'
torch==2.5.1
torchaudio==2.5.1
numpy>=2.0,<2.3
scipy>=1.13,<2.0
EOF

# 4. NATTEN 0.17.4 prebuilt wheel from GitHub Releases (avoids expired shi-labs.com TLS;
#    note: natten==0.17.5 removes legacy natten1dav/natten2dav symbols required by allin1)
echo "[setup_vast] Installing NATTEN 0.17.4+torch250cu124 from GitHub Releases..."
uv pip install --python "$PY" --constraint "$CONSTRAINTS_FILE" \
  "https://github.com/SHI-Labs/NATTEN/releases/download/v0.17.4/natten-0.17.4%2Btorch250cu124-cp311-cp311-linux_x86_64.whl"

# 5. madmom from CPJKU/madmom@main (Python 3.11 + NumPy 2 compatible, required by allin1 at runtime)
echo "[setup_vast] Installing CPJKU/madmom (no-build-isolation)..."
uv pip install --python "$PY" --no-build-isolation --constraint "$CONSTRAINTS_FILE" \
  "madmom @ git+https://github.com/CPJKU/madmom.git"

# 6. Audio AI + Whisper + Worker runtime deps
echo "[setup_vast] Installing allin1, demucs, audio-separator[gpu], faster-whisper..."
uv pip install --python "$PY" \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --constraint "$CONSTRAINTS_FILE" \
  "allin1>=1.1.0" \
  "demucs>=4.0" \
  "audio-separator[gpu]>=0.30" \
  "faster-whisper>=1.1" \
  "huggingface-hub>=0.26" \
  "soundfile>=0.12.1" \
  "pydantic>=2.10" \
  "pydantic-settings>=2.7" \
  "typer>=0.15" \
  "omegaconf>=2.3" \
  "ml_collections>=0.1.1" \
  "einops>=0.8" \
  "librosa>=0.10"

# 7. Ensure onnxruntime-gpu (CUDA 12 + cuDNN 9) is not shadowed by CPU onnxruntime from faster-whisper
echo "[setup_vast] Pinning onnxruntime-gpu==1.22.0 for CUDA 12 + cuDNN 9..."
uv pip uninstall --python "$PY" onnxruntime >/dev/null 2>&1 || true
uv pip install --python "$PY" --reinstall --no-deps "onnxruntime-gpu==1.22.0"

# 8. Install dijay editable (without pulling local-only essentia/pyrubberband) if repo synced to WORKDIR
if [[ -f "$WORKDIR/pyproject.toml" ]]; then
  if [[ ! -f "$WORKDIR/AGENTS.md" ]]; then
    touch "$WORKDIR/AGENTS.md"
  fi
  echo "[setup_vast] Installing editable dijay (--no-deps) from $WORKDIR..."
  uv pip install --python "$PY" --no-deps -e "$WORKDIR"
fi

# 9. Download Apollo Universal weights + config (HF Space URL + mirror)
APOLLO_CKPT="$MODELS_DIR/apollo/apollo_model_uni.ckpt"
APOLLO_CFG="$MODELS_DIR/apollo/config_apollo_uni.yaml"
if [[ ! -s "$APOLLO_CKPT" ]]; then
  echo "[setup_vast] Downloading apollo_model_uni.ckpt..."
  curl -fL --retry 3 \
    "https://huggingface.co/spaces/patriotyk/Apollo/resolve/main/weights/apollo_model_uni.ckpt" \
    -o "$APOLLO_CKPT" || \
  curl -fL --retry 3 \
    "https://huggingface.co/Sucial/MSST-WebUI/resolve/main/All_Models/single_stem_models/apollo_model_uni.ckpt" \
    -o "$APOLLO_CKPT"
fi
if [[ ! -s "$APOLLO_CFG" ]]; then
  echo "[setup_vast] Downloading config_apollo_uni.yaml..."
  curl -fL --retry 3 \
    "https://huggingface.co/spaces/patriotyk/Apollo/resolve/main/configs/config_apollo_uni.yaml" \
    -o "$APOLLO_CFG"
fi

# 10. Pre-warm BS-RoFormer, HTDemucs, allin1 harmonix-all, and faster-whisper large-v3-turbo
if [[ "$SKIP_WARM" != "1" ]]; then
  echo "[setup_vast] Pre-warming models and verifying CUDA stack..."
  "$PY" - "$MODELS_DIR" << 'PYEOF'
import sys
from pathlib import Path
import torch, torchaudio, natten, madmom, allin1, faster_whisper, onnxruntime
from audio_separator.separator import Separator
from demucs.pretrained import get_model
from allin1.models import load_pretrained_model

models_dir = Path(sys.argv[1])
assert torch.cuda.is_available(), "CUDA is not available"
print("CUDA device:", torch.cuda.get_device_name(0), "torch:", torch.__version__, "ort:", onnxruntime.__version__)
sep = Separator(model_file_dir=str(models_dir / "audio_separator"))
sep.load_model("model_bs_roformer_ep_317_sdr_12.9755.ckpt")
get_model("htdemucs_ft")
load_pretrained_model("harmonix-all", device="cpu")
faster_whisper.download_model("large-v3-turbo")
print("All models warmed successfully.")
PYEOF
fi

echo "[setup_vast] Done."
