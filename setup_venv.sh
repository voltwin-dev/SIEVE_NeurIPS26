#!/usr/bin/env bash
#
# setup_venv.sh — virtual environment for this repository (CUDA 12.8, torch 2.7.1; used on B200 GPUs)
#
# Creates .venv in the repository root. Installs in a deliberate order so the
# compiled PyG wheels resolve against the right torch build, and so xformers
# doesn't drag in a different torch:
#   1. PyTorch family (torch / torchvision / torchaudio, +cu128)
#   2. PyTorch Geometric
#   3. PyG companion wheels (scatter / sparse / cluster / spline-conv / pyg-lib)
#   4. xformers (--no-deps)
#   5. everything else in requirements.txt
#
# Usage:
#   ./setup_venv.sh
#
set -euo pipefail
cd "$(dirname "$0")"   # always build the venv in the repository root

# --- Config -----------------------------------------------------------------
PYTHON_VERSION="3.11"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"
PYG_INDEX="https://data.pyg.org/whl/torch-2.7.0+cu128.html"   # pt27cu128 wheels live here
REQUIREMENTS="requirements.txt"
# ----------------------------------------------------------------------------

echo ">>> [0/5] Recreating venv on Python ${PYTHON_VERSION} (can't repin in place)"
deactivate 2>/dev/null || true
rm -rf .venv
uv venv --python "${PYTHON_VERSION}"
# shellcheck disable=SC1091
source .venv/bin/activate

echo ">>> [1/5] PyTorch family (cu128)"
uv pip install \
  torch==2.7.1+cu128 \
  torchvision==0.22.1+cu128 \
  torchaudio==2.7.1+cu128 \
  --extra-index-url "${TORCH_INDEX}"

echo ">>> [2/5] PyTorch Geometric"
uv pip install torch-geometric==2.8.0

echo ">>> [3/5] PyG companion wheels (pinned, from PyG index)"
uv pip install \
  torch-scatter==2.1.2+pt27cu128 \
  torch-sparse==0.6.18+pt27cu128 \
  torch-cluster==1.6.3+pt27cu128 \
  torch-spline-conv==1.2.2+pt27cu128 \
  pyg-lib==0.5.0+pt27cu128 \
  --find-links "${PYG_INDEX}"

echo ">>> [4/5] xformers (--no-deps so it won't touch torch)"
uv pip install xformers==0.0.31 --no-deps

echo ">>> [5/5] The rest (${REQUIREMENTS})"
uv pip install -r "${REQUIREMENTS}" 

echo ">>> Done. Activate with: source .venv/bin/activate"