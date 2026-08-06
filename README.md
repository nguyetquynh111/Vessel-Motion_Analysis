# Coronary Motion Inference

This repo is trimmed for one job: run coronary vessel segmentation-guided motion analysis on paired LCA/RCA angiography videos with the bundled nnU-Net model.

Primary command:

```bash
./run_dual_pipeline.sh lca.mp4 rca.mp4 dual_output
```

## What stays in this repo

- `coronary_motion_pipeline.py`: frame preprocessing, nnU-Net segmentation, optical flow, metrics, plots, overlays
- `run_pipeline.sh`: single-video launcher
- `run_dual_pipeline.sh`: paired LCA/RCA launcher and summary writer
- `nnUNet_results/`: trained model weights and required nnU-Net metadata
- `ICA_NJ_BinarySeg/`: original ICA dataset kept as requested
- `lca.mp4`, `rca.mp4`: sample inputs

## Environment setup

The launchers default to the Conda environment `heart_vessels`. You can override that with `HEART_VESSELS_ENV=<env_name>`.

Recommended setup:

```bash
./create_env.sh
```

This script creates the full Conda environment needed by:

- `run_pipeline.sh`
- `run_dual_pipeline.sh`
- `train_nnunet.sh`

Optional rebuild:

```bash
RECREATE_ENV=1 ./create_env.sh
```

Important:

- Keep `numpy<2`. Torch 2.1.2 and this nnU-Net setup are not reliable with NumPy 2.x.
- `run_pipeline.sh` defaults to `NNUNET_DEVICE=cpu` for portability. Set `NNUNET_DEVICE=cuda` if you want GPU inference.

## Run

Single vessel:

```bash
./run_pipeline.sh lca.mp4 lca_output
```

Dual vessel comparison:

```bash
./run_dual_pipeline.sh lca.mp4 rca.mp4 dual_output
```

GPU example:

```bash
NNUNET_DEVICE=cuda ./run_dual_pipeline.sh lca.mp4 rca.mp4 dual_output
```

## Train nnU-Net

Train one fold:

```bash
./train_nnunet.sh 0
```

Train all 5 folds:

```bash
./train_nnunet.sh all
```

What `train_nnunet.sh` does:

- converts `ICA_NJ_BinarySeg/V1.0/ICA_PNG` and `ICA_NJ_BinarySeg/V1.0/label` into nnU-Net `imagesTr/labelsTr`
- writes `nnUNet_raw/Dataset001_Coronary/dataset.json`
- runs `nnUNetv2_plan_and_preprocess`
- runs `nnUNetv2_train`

Optional environment overrides:

- `NNUNET_TRAIN_DEVICE=cuda|cpu`
- `NNUNET_NUM_GPUS=1`
- `NNUNET_PREPROCESS_PROCESSES=4`
- `NNUNET_PLAN_PROCESSES=8`

## Output layout

`run_dual_pipeline.sh` creates:

- `dual_output/LCA/`
- `dual_output/RCA/`
- `dual_output/motion_summary.txt`

Each vessel folder contains:

- `metrics_summary.csv`
- `framewise_features.csv`
- `motion_signal_raw.csv`
- `motion_signal_smoothed.csv`
- `motion_signal_plot.png`
- `motion_histogram.png`
- `overlay_video.mp4`
- `overlay_images/`

What each file means:

- `dual_output/motion_summary.txt`: patient-level text report comparing LCA and RCA. This is the quickest file to read if you want the final summary.
- `dual_output/LCA/metrics_summary.csv` and `dual_output/RCA/metrics_summary.csv`: one-row-per-metric summary tables for each vessel. These contain the main quantitative outputs such as motion mean, temporal amplitude, peak count, periodicity, and smoothness.
- `dual_output/LCA/framewise_features.csv` and `dual_output/RCA/framewise_features.csv`: per-frame or per-frame-pair features used by the pipeline, including raw motion, directional statistics, vessel area, mask overlap, and stable-window flags.
- `dual_output/LCA/motion_signal_raw.csv` and `dual_output/RCA/motion_signal_raw.csv`: the cleaned raw motion signal over time after vessel-restricted motion aggregation and outlier suppression.
- `dual_output/LCA/motion_signal_smoothed.csv` and `dual_output/RCA/motion_signal_smoothed.csv`: the smoothed version of the motion signal used for downstream peak detection and several temporal metrics.
- `dual_output/LCA/motion_signal_plot.png` and `dual_output/RCA/motion_signal_plot.png`: line plots showing raw and smoothed motion signals over time.
- `dual_output/LCA/motion_histogram.png` and `dual_output/RCA/motion_histogram.png`: histograms showing the distribution of motion values for each vessel.
- `dual_output/LCA/overlay_video.mp4` and `dual_output/RCA/overlay_video.mp4`: original video with vessel contours and sparse optical-flow arrows drawn on top for qualitative review.
- `dual_output/LCA/overlay_images/` and `dual_output/RCA/overlay_images/`: frame-by-frame overlay images extracted from the overlay video for quick inspection or figure export.

## Notes

- The bundled model path is `nnUNet_results/Dataset001_Coronary/nnUNetTrainer__nnUNetPlans__2d/`.
- `run_pipeline.sh` checks that the required model files exist before execution.
- The pipeline writes temporary nnU-Net intermediates under `/tmp` unless you pass a custom `--segmentation_work_dir`.
