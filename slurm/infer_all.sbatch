#!/usr/bin/env bash
# Run track_bifurcations_match.py on every MP4 in data/ and build the review platform.
#
# Submit from the repo root, typically chained after training:
#   train_id=$(sbatch --parsable slurm/train_nnunet.sbatch)
#   sbatch --dependency=afterok:$train_id slurm/infer_all.sbatch
# Overrides: DATA_DIR (default data), OUTPUT_ROOT (default outputs), PLATFORM_DIR (default platform),
#   DENVER_ENV (default denver).
#SBATCH --job-name=vessel_infer
#SBATCH --partition=farsightQ
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ -f infer_restore_full_component.py ]] || { echo "Submit from the repository root" >&2; exit 2; }
mkdir -p logs

DATA_DIR="${DATA_DIR:-data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
PLATFORM_DIR="${PLATFORM_DIR:-platform}"


source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${DENVER_ENV:-denver}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/${USER}-mpl-${SLURM_JOB_ID:-local}"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT"

echo "[$(date)] host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-none}"
shopt -s nullglob
videos=("$DATA_DIR"/*.mp4)
(( ${#videos[@]} )) || { echo "No MP4 files in $DATA_DIR" >&2; exit 2; }

failed=()
for video in "${videos[@]}"; do
  name="$(basename "${video%.*}")"
  echo "[$(date)] ==> $name"
  if ! python track_bifurcations_match.py --input "$video" --output "$OUTPUT_ROOT/$name" --device cuda --reuse-cache; then
    failed+=("$name")
    echo "FAILED: $name (see $OUTPUT_ROOT/$name/pipeline.log)" >&2
  fi
done

python build_dashboard.py --outputs "$OUTPUT_ROOT" --platform "$PLATFORM_DIR"

echo "[$(date)] Done. Open $PWD/$PLATFORM_DIR/index.html"
if (( ${#failed[@]} )); then
  echo "Failed videos: ${failed[*]}" >&2
  exit 1
fi
