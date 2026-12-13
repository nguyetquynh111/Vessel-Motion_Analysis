# Coronary vessel motion analysis

Segment coronary arteries in angiography videos with nnU-Net, track vessel bifurcations through the cine, measure contrast density at each bifurcation, and review the results in a static web platform.

## Repository layout

| Path | Purpose |
|---|---|
| `nnunet_adapter/` | nnU-Net model discovery and predict command (`inference.py`); frame preprocessing shared by training and inference (`preprocess.py`) |
| `scripts/prepare_ica_nj_nnunet.py` | Converts ICA_NJ_BinarySeg into nnU-Net `Dataset001_Coronary` and writes patient-grouped folds |
| `slurm/train_nnunet.sbatch` | Trains the coronary nnU-Net (2d, fold 0) |
| `track_bifurcations.py` | Bifurcation tracker, **RAFT baseline**: optical-flow prediction + snapping to the skeleton |
| `track_bifurcations_match.py` | Bifurcation tracker, **no optical flow**: per-frame detection + Hungarian matching + short-gap interpolation |
| `scripts/evaluate_tracks.py` | Compares tracker outputs: on-vessel accuracy, continuity, identity-switch proxies |
| `build_dashboard.py`, `platform_template/index.html` | Build the review platform from tracker outputs |
| `slurm/infer_all.sbatch` | Runs a tracker on every video in `data/` and builds the platform |
| `infer_restore_full_component.py` | Earlier method: restores one full-tree template per frame with RAFT (kept for reference) |

## Setup

```bash
bash create_env.sh                                    # conda env "denver"
git clone https://github.com/kirito878/denver.git denver
(cd denver/RAFT && bash download_models.sh)          # -> denver/RAFT/models/raft-things.pth
git clone https://github.com/MIILab-MTU/ICA_NJ_BinarySeg.git
```

`data/` (patient videos), `ICA_NJ_BinarySeg/`, `nnUNet_*`, `outputs*/`, `platform/` and `logs/` are git-ignored.

## Training nnU-Net (Slurm)

```bash
mkdir -p logs
sbatch slurm/train_nnunet.sbatch
```

1. `scripts/prepare_ica_nj_nnunet.py` converts the 616 ICA_NJ image/label pairs into `nnUNet_raw/Dataset001_Coronary`. Images go through the same `nnunet_adapter/preprocess.py` transform used at inference (min-max stretch, CLAHE, Gaussian blur). Labels are thresholded at >127 because some are anti-aliased.
2. `nnUNetv2_plan_and_preprocess -c 2d`.
3. A 5-fold `splits_final.json` grouped by patient (`nj_<id>`), so views of one patient never appear in both train and validation.
4. `nnUNetv2_train 1 2d 0` (default `nnUNetTrainer`, about 32 s per epoch on one RTX 6000 Ada). Resubmitting resumes from the latest checkpoint.

Overrides: `TRAINER`, `FOLD`, `NUM_GPUS`, `DENVER_ENV`. Inference uses `checkpoint_best.pth` (or `checkpoint_final.pth`) under `nnUNet_results/Dataset001_Coronary/<trainer>__nnUNetPlans__2d/fold_0/`. Set `VESSEL_NNUNET_RESULTS` to use a different results root.

## Bifurcation tracking

Both trackers share the same front end and outputs:

- nnU-Net segments every frame (`--masks-dir` reuses existing masks instead).
- Each mask is skeletonized, short terminal spurs are pruned, and circular markers are placed along the centerline every 5 px.
- A bifurcation is a junction with exactly 3 non-spur branches; junctions with 4 or more branches are usually two vessels crossing in projection and are skipped.
- The reference frame `t` is the frame with the largest vessel area. Tracking covers `t-3` to the last frame. Bifurcations present on `t` become the candidates that the platform lets the user pick.
- Density at each bifurcation:
  - `sum_density`: the sum of `255 - I` over a disk of `--roi-radius` px (default 20) on the raw grayscale. This is the quantity plotted on the platform.
  - Optical density `ln(I_background / I)` at the junction and on its three branches, kept for reference.
- Output per video: `tracks.json`, `masks/`, `summary.json`, `pipeline.log`.

### RAFT baseline: `track_bifurcations.py`

Starting from `t`, each point is moved forward and backward one frame at a time by RAFT flow between consecutive frames. It is then snapped to a detected bifurcation within 12 px, else to the nearest centerline pixel within 8 px, else the flow prediction is kept and the frame is marked interpolated.

RAFT runs on the angiogram crop only. On the full 1920x1080 screen recording, the black margins make RAFT return flows of hundreds of pixels, even for identical frames.

### Detection + matching: `track_bifurcations_match.py`

1. Bifurcations are detected independently in every frame, each with its branch directions and widths.
2. Duplicate frames are recognised from the image (the recordings repeat 50-60% of frames). Matching runs only between distinct images, and duplicates inherit the result of the image they repeat. Every original frame index and timestamp is kept in `tracks.json` (`timestamps`, `duplicate_of`).
3. Consecutive distinct images are matched in three steps:
   - Mutual-nearest pairs with agreeing branch directions give a local motion estimate.
   - Each track's position is predicted from that local motion.
   - A gated Hungarian assignment links tracks to detections, with cost = distance + branch-angle difference + width ratio. The gates (`--match-radius`, `--max-angle`) prevent linking unrelated bifurcations.
4. A track missing for up to `--max-gap` distinct images is linearly interpolated when it reappears. After a longer gap the track turns dormant: it keeps drifting with the local motion of its neighbours, and a free detection within `--relink-radius` px of that prediction, with matching branch geometry, continues the same identity within `--relink-window` distinct images. The frames in between stay untracked.
5. Forward and backward passes are both run, and their identity agreement is reported in `summary.json`.

### Comparing trackers

```bash
python scripts/evaluate_tracks.py outputs_compare/match/<video> outputs_compare/raft/<video>
```

It reports, for each tracker:

- **On-vessel accuracy:** the share of tracked positions within 3 px of the vessel mask, overall and per state.
- **Continuity:** tracked share of the span, longest unbroken run, number of breaks, and share of candidates still tracked at the end.
- **Jump events:** an identity-switch proxy. A jump is a step whose displacement differs from the median displacement of all tracks in that step by more than 20 px.
- **Forward/backward agreement:** for the matching tracker only.

## Review platform

```bash
python build_dashboard.py --outputs outputs --platform platform
python -m http.server -d platform 8000      # or open platform/index.html directly
```

The platform has one card per video, laid out in two columns. Each card contains:

- Original, AI overlay and segmentation-mask panels, with centerline markers drawn as cyan circles.
- A white ring on every candidate bifurcation. Clicking a ring shows that bifurcation; clicking another ring switches to it.
- A chart of the selected bifurcation's sum density against source frame, on one shared y-scale across all videos.
  - Interpolated frames are drawn as violet dots and break the line.
  - The dashed amber line and the "Displayed frame k · source N" label mark the current frame.
  - Clicking the chart or using the arrow keys changes frames.
- A Play button, a CSV export and a data table.

`slurm/infer_all.sbatch` runs `track_bifurcations_match.py` (the main tracker) on every `data/*.mp4` into `outputs/` and then builds `platform/`.

`platform/` contains frames from patient videos; share it only where that is permitted.

## Earlier method: full-component restoration

```bash
python infer_restore_full_component.py --input RCA_ori.mp4 --output outputs/RCA_restored --device cuda
```

This method picks the frame whose largest connected component is biggest as a canonical vessel tree. It then warps that tree to every frame with direct anchor-to-frame RAFT flow, falling back to a similarity transform when the flow is unreliable. It writes one binary mask per frame (`restored_masks/`), overlays, `overlay.mp4` and `summary.json`.

It runs RAFT on the full frame, so on screen recordings it is affected by the black-margin problem described above.
