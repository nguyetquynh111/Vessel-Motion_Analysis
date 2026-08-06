#!/usr/bin/env bash

set -euo pipefail

usage() {
  echo "Usage: $0 INPUT_VIDEO OUTPUT_DIR [extra args...]"
  exit 1
}

fail() {
  printf 'Error: %s\n' "$*" >&2
  exit 1
}

to_abs_path() {
  local path="$1"

  case "$path" in
    /*) printf '%s\n' "$path" ;;
    *) printf '%s/%s\n' "$(pwd)" "$path" ;;
  esac
}

require_file() {
  local path="$1"
  [ -f "$path" ] || fail "Required file not found: $path"
}

if [ "$#" -lt 2 ]; then
  usage
fi

INPUT_VIDEO="$(to_abs_path "$1")"
OUTPUT_DIR="$(to_abs_path "$2")"
EXTRA_ARGS=("${@:3}")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$SCRIPT_DIR"

ENV_NAME="${HEART_VESSELS_ENV:-heart_vessels}"
CONDA_BASE="${CONDA_BASE:-/opt/anaconda3}"
MODEL_ROOT="$REPO_ROOT/nnUNet_results/Dataset001_Coronary/nnUNetTrainer__nnUNetPlans__2d"
NNUNET_DEVICE="${NNUNET_DEVICE:-cpu}"

require_file "$INPUT_VIDEO"
require_file "$REPO_ROOT/coronary_motion_pipeline.py"
require_file "$MODEL_ROOT/plans.json"
require_file "$MODEL_ROOT/dataset.json"
require_file "$MODEL_ROOT/fold_0/checkpoint_best.pth"

mkdir -p "$OUTPUT_DIR"

export nnUNet_raw="$REPO_ROOT/nnUNet_raw"
export nnUNet_preprocessed="$REPO_ROOT/nnUNet_preprocessed"
export nnUNet_results="$REPO_ROOT/nnUNet_results"
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/${USER}/matplotlib-pipeline}"
mkdir -p "$MPLCONFIGDIR"

cd "$REPO_ROOT"

PYTHON_RUNNER=()
if command -v nnUNetv2_predict >/dev/null 2>&1; then
  PYTHON_RUNNER=(python)
elif [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  if conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
    PYTHON_RUNNER=(conda run --no-capture-output -n "$ENV_NAME" python)
  else
    fail "Conda environment '$ENV_NAME' was not found"
  fi
else
  fail "nnUNetv2_predict is not on PATH and Conda was not found at $CONDA_BASE"
fi

echo "Running coronary motion pipeline..."
echo "Input:  $INPUT_VIDEO"
echo "Output: $OUTPUT_DIR"
echo "Runner: ${PYTHON_RUNNER[*]}"
echo "Device: $NNUNET_DEVICE"

"${PYTHON_RUNNER[@]}" coronary_motion_pipeline.py \
  --input_video "$INPUT_VIDEO" \
  --output_dir "$OUTPUT_DIR" \
  --dataset_name Dataset001_Coronary \
  --config 2d \
  --trainer nnUNetTrainer \
  --plans nnUNetPlans \
  --checkpoint checkpoint_best.pth \
  --folds 0 \
  --npp 1 \
  --nps 1 \
  --device "$NNUNET_DEVICE" \
  --min_component_size 100 \
  --smoothing_method savitzky_golay \
  --smoothing_window 11 \
  --savgol_polyorder 2 \
  --direction_magnitude_threshold 0.1 \
  --flow_magnitude_threshold 0.05 \
  --clahe_clip_limit 2.0 \
  --clahe_tile_grid_size 8 \
  --gaussian_sigma 1.0 \
  --arrow_step 24 \
  --arrow_scale 3.0 \
  --arrow_thickness 1 \
  --overlay_stride 1 \
  --disable_progress_bar \
  "${EXTRA_ARGS[@]}"

echo "Done."
