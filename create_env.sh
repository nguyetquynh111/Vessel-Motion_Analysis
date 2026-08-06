#!/usr/bin/env bash

set -euo pipefail

ENV_NAME="${HEART_VESSELS_ENV:-heart_vessels}"
CONDA_BASE="${CONDA_BASE:-/opt/anaconda3}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"

fail() {
  printf 'Error: %s\n' "$*" >&2
  exit 1
}

if [ ! -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
  fail "Conda was not found at $CONDA_BASE"
fi

source "$CONDA_BASE/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
  if [ "${RECREATE_ENV:-0}" = "1" ]; then
    echo "Removing existing environment: $ENV_NAME"
    conda remove -y -n "$ENV_NAME" --all
  else
    echo "Environment already exists: $ENV_NAME"
    echo "Set RECREATE_ENV=1 if you want to rebuild it from scratch."
  fi
fi

if ! conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
  echo "Creating environment: $ENV_NAME"
  conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION"
fi

echo "Installing packages into: $ENV_NAME"
conda run --no-capture-output -n "$ENV_NAME" python -m pip install --upgrade pip
conda run --no-capture-output -n "$ENV_NAME" python -m pip install "numpy<2"
conda run --no-capture-output -n "$ENV_NAME" python -m pip install torch==2.1.2 torchvision==0.16.2
conda run --no-capture-output -n "$ENV_NAME" python -m pip install nnunetv2 SimpleITK nibabel
conda run --no-capture-output -n "$ENV_NAME" python -m pip install \
  "numpy<2" \
  pandas \
  scipy \
  matplotlib \
  "opencv-python==4.10.0.84" \
  scikit-image \
  pillow \
  imageio \
  tqdm \
  scikit-learn \
  fasteners
conda run --no-capture-output -n "$ENV_NAME" python -m pip install "numpy<2"

echo "Verifying environment"
conda run --no-capture-output -n "$ENV_NAME" python - <<'PY'
import cv2
import numpy
import pandas
import scipy
import SimpleITK
import torch
import skimage
import nnunetv2

print("Environment verification passed")
print("numpy:", numpy.__version__)
print("torch:", torch.__version__)
print("opencv:", cv2.__version__)
print("scikit-image:", skimage.__version__)
print("SimpleITK:", SimpleITK.Version())
print("nnunetv2:", nnunetv2.__file__)
PY

echo
echo "Done."
echo "Activate with:"
echo "  source \"$CONDA_BASE/etc/profile.d/conda.sh\""
echo "  conda activate \"$ENV_NAME\""
