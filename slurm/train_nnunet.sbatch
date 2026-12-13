#!/usr/bin/env bash
# Train the coronary nnU-Net (Dataset001_Coronary, 2d, fold 0) on ICA_NJ_BinarySeg.
# Produces nnUNet_results/Dataset001_Coronary/<TRAINER>__nnUNetPlans__2d/fold_0/checkpoint_best.pth,
# which infer_restore_full_component.py discovers automatically.
#
# Submit from the repo root:
#   sbatch slurm/train_nnunet.sbatch
# Overrides (env vars): TRAINER (default nnUNetTrainer = 1000 epochs; nnUNetTrainer_250epochs is ~4x faster),
#   FOLD (default 0), NUM_GPUS (default 1; also change --gres), DENVER_ENV (default denver).
# Re-submitting resumes from the latest checkpoint of the same trainer/fold.
#SBATCH --job-name=nnunet_coronary
#SBATCH --partition=farsightQ
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ -f infer_restore_full_component.py ]] || { echo "Submit from the repository root" >&2; exit 2; }
mkdir -p logs

TRAINER="${TRAINER:-nnUNetTrainer}"
FOLD="${FOLD:-0}"
NUM_GPUS="${NUM_GPUS:-1}"
DATASET_ID=1
DATASET_NAME=Dataset001_Coronary

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${DENVER_ENV:-denver}"

export nnUNet_raw="$PWD/nnUNet_raw"
export nnUNet_preprocessed="$PWD/nnUNet_preprocessed"
export nnUNet_results="$PWD/nnUNet_results"
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-12}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/${USER}-mpl-$SLURM_JOB_ID"
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results" "$MPLCONFIGDIR"

echo "[$(date)] host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-none} trainer=$TRAINER fold=$FOLD"
nvidia-smi --query-gpu=name,memory.total --format=csv

# 1) ICA_NJ -> nnUNet_raw (skipped if already converted)
python scripts/prepare_ica_nj_nnunet.py

# 2) Fingerprint, plan and preprocess the 2d configuration (skipped if already done)
if [[ ! -d "$nnUNet_preprocessed/$DATASET_NAME/nnUNetPlans_2d" ]]; then
  nnUNetv2_plan_and_preprocess -d "$DATASET_ID" -c 2d --verify_dataset_integrity -np 8
fi

# 3) Patient-grouped folds so views of one patient never sit in both train and val
if [[ ! -f "$nnUNet_preprocessed/$DATASET_NAME/splits_final.json" ]]; then
  python scripts/prepare_ica_nj_nnunet.py --write-splits "$nnUNet_preprocessed/$DATASET_NAME"
fi

# 4) Train (resume if a checkpoint for this trainer/fold already exists)
FOLD_DIR="$nnUNet_results/$DATASET_NAME/${TRAINER}__nnUNetPlans__2d/fold_$FOLD"
RESUME=()
if [[ -f "$FOLD_DIR/checkpoint_latest.pth" || -f "$FOLD_DIR/checkpoint_final.pth" ]]; then
  RESUME=(--c)
  echo "Resuming from $FOLD_DIR"
fi
nnUNetv2_train "$DATASET_ID" 2d "$FOLD" -tr "$TRAINER" -num_gpus "$NUM_GPUS" "${RESUME[@]}"

ls -la "$FOLD_DIR"
[[ -f "$FOLD_DIR/checkpoint_best.pth" ]] || { echo "checkpoint_best.pth missing" >&2; exit 1; }
echo "[$(date)] Training finished: $FOLD_DIR/checkpoint_best.pth"
