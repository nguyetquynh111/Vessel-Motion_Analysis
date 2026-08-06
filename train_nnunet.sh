#!/usr/bin/env bash

set -euo pipefail

usage() {
  echo "Usage: $0 [FOLD|all]"
  echo "Examples:"
  echo "  $0 0"
  echo "  $0 all"
  exit 1
}

fail() {
  printf 'Error: %s\n' "$*" >&2
  exit 1
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$SCRIPT_DIR"

ENV_NAME="${HEART_VESSELS_ENV:-heart_vessels}"
CONDA_BASE="${CONDA_BASE:-/opt/anaconda3}"
DATASET_ID="${NNUNET_DATASET_ID:-1}"
DATASET_NAME="${NNUNET_DATASET_NAME:-Dataset001_Coronary}"
CONFIG="${NNUNET_CONFIG:-2d}"
TRAINER="${NNUNET_TRAINER:-nnUNetTrainer}"
PLANS="${NNUNET_PLANS:-nnUNetPlans}"
PREPROCESS_PROCESSES="${NNUNET_PREPROCESS_PROCESSES:-4}"
PLAN_AND_PREPROCESS_PROCESSES="${NNUNET_PLAN_PROCESSES:-8}"
NUM_GPUS="${NNUNET_NUM_GPUS:-1}"
FOLD="${1:-0}"

if [ ! -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
  fail "Conda was not found at $CONDA_BASE"
fi

if [ ! -d "$REPO_ROOT/ICA_NJ_BinarySeg/V1.0/ICA_PNG" ]; then
  fail "Missing image directory: $REPO_ROOT/ICA_NJ_BinarySeg/V1.0/ICA_PNG"
fi

if [ ! -d "$REPO_ROOT/ICA_NJ_BinarySeg/V1.0/label" ]; then
  fail "Missing label directory: $REPO_ROOT/ICA_NJ_BinarySeg/V1.0/label"
fi

if [ -z "${NNUNET_TRAIN_DEVICE:-}" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    TRAIN_DEVICE="cuda"
  else
    TRAIN_DEVICE="cpu"
  fi
else
  TRAIN_DEVICE="$NNUNET_TRAIN_DEVICE"
fi

source "$CONDA_BASE/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
  fail "Conda environment '$ENV_NAME' does not exist. Run ./create_env.sh first."
fi

export REPO_ROOT
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export nnUNet_raw="$REPO_ROOT/nnUNet_raw"
export nnUNet_preprocessed="$REPO_ROOT/nnUNet_preprocessed"
export nnUNet_results="$REPO_ROOT/nnUNet_results"
export IMG_DIR="$REPO_ROOT/ICA_NJ_BinarySeg/V1.0/ICA_PNG"
export LABEL_DIR="$REPO_ROOT/ICA_NJ_BinarySeg/V1.0/label"
export DATASET_NAME
export DATASET_ID

mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"

echo "Preparing Dataset001_Coronary in nnUNet_raw"
conda run --no-capture-output -n "$ENV_NAME" python - <<'PY'
import json
import os
from pathlib import Path

import cv2
import numpy as np
import SimpleITK as sitk


def write_nifti(array: np.ndarray, path: Path) -> None:
    image = sitk.GetImageFromArray(array)
    sitk.WriteImage(image, str(path))


img_dir = Path(os.environ["IMG_DIR"])
label_dir = Path(os.environ["LABEL_DIR"])
dataset_name = os.environ["DATASET_NAME"]
raw_root = Path(os.environ["nnUNet_raw"])
dataset_dir = raw_root / dataset_name
images_tr = dataset_dir / "imagesTr"
labels_tr = dataset_dir / "labelsTr"

images_tr.mkdir(parents=True, exist_ok=True)
labels_tr.mkdir(parents=True, exist_ok=True)

for existing_file in images_tr.glob("*.nii.gz"):
    existing_file.unlink()
for existing_file in labels_tr.glob("*.nii.gz"):
    existing_file.unlink()

image_names = {path.name for path in img_dir.glob("*.png")}
label_names = {path.name for path in label_dir.glob("*.png")}
common_names = sorted(image_names & label_names)

if not common_names:
    raise RuntimeError("No matched image/label pairs were found.")

for index, name in enumerate(common_names):
    image_path = img_dir / name
    label_path = label_dir / name

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    label = cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
      raise RuntimeError(f"Failed to read image: {image_path}")
    if label is None:
      raise RuntimeError(f"Failed to read label: {label_path}")
    if image.shape != label.shape:
      raise RuntimeError(f"Shape mismatch for {name}: image {image.shape}, label {label.shape}")

    image_case = f"case_{index:03d}_0000.nii.gz"
    label_case = f"case_{index:03d}.nii.gz"

    write_nifti(image.astype(np.float32), images_tr / image_case)
    write_nifti((label > 0).astype(np.uint8), labels_tr / label_case)

dataset_json = {
    "channel_names": {"0": "grayscale"},
    "labels": {"background": 0, "vessel": 1},
    "numTraining": len(common_names),
    "file_ending": ".nii.gz",
}

(dataset_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=4))
print(f"Prepared {len(common_names)} cases in {dataset_dir}")
PY

echo "Running nnU-Net planning and preprocessing"
conda run --no-capture-output -n "$ENV_NAME" nnUNetv2_plan_and_preprocess \
  -d "$DATASET_ID" \
  --verify_dataset_integrity \
  --clean \
  -c "$CONFIG" \
  -npfp "$PLAN_AND_PREPROCESS_PROCESSES" \
  -np "$PREPROCESS_PROCESSES"

run_train() {
  local fold="$1"
  echo "Starting training for fold $fold"
  conda run --no-capture-output -n "$ENV_NAME" nnUNetv2_train \
    "$DATASET_ID" \
    "$CONFIG" \
    "$fold" \
    -tr "$TRAINER" \
    -p "$PLANS" \
    -num_gpus "$NUM_GPUS" \
    -device "$TRAIN_DEVICE"
}

case "$FOLD" in
  all)
    for fold in 0 1 2 3 4; do
      run_train "$fold"
    done
    ;;
  0|1|2|3|4)
    run_train "$FOLD"
    ;;
  *)
    usage
    ;;
esac

echo "Training finished."
