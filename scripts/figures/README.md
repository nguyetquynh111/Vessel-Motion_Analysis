# Chapter 15 figures

Scripts for Figures 3, 4 and 6. Everything runs locally and writes to `outputs/figures/` (git-ignored, because it contains patient images).

## Requirements

Python 3.10+ with `opencv-python`, `numpy`, `scipy`, `scikit-image`, `matplotlib`, `networkx` and `pillow`. The project's `denver` conda environment already has them; no GPU is needed.

Figures 3 and 6 read the per-frame nnU-Net masks in `outputs/<video>/nnunet_masks/`. If they are missing, run `slurm/infer_all.sbatch` first.

## Usage

```bash
conda activate denver
python scripts/figures/inspect_videos.py                  # contact sheets + candidate frames
python scripts/figures/figure3_temporal_segmentation.py   # one figure
python scripts/figures/generate_all_figures.py            # all figures, captions, validation
python scripts/figures/generate_all_figures.py --inspect  # the same, plus inspection
```

Every script accepts `--config other.json`.

## Changing frames and layout

Edit `figure_config.json`, then rerun.

| Setting | Meaning |
|---|---|
| `cases` | Anonymous ID -> position in the sorted `data/*.mp4` list, content hash, and `image_box` (removes the viewer's title bar and date) |
| `sequence.frames` | Selected frames. The key is the phase; a suffix adds another frame of the same phase (`washout_2`) |
| `sequence.phase_spans` | Phase limits drawn on the timeline |
| `sequence.display_range` | Gray window shared by all XCA panels |
| `sequence.signal_roi`, `baseline_frames`, `curve_smoothing_frames` | Contrast curve |
| `lumen.reference_polygon` | Part of the reference prediction kept as the vessel subtree; redraw it if the reference frame changes |
| `figure3`, `figure4`, `figure6` | Figure size, crops, magnified regions, arrow positions |
| `style` | Fonts, sizes, colors, PNG resolution |

`image_box` is in video pixels. All other coordinates are relative to `image_box`. Adding or removing a video changes the sort order; the content hash then stops the scripts until `video_index` is updated.

Use `video_contact_sheets/video_inspection.json` for candidate frames. They are screening aids only.

## What each panel contains

| Panel | Content |
|---|---|
| 3a | Real XCA; curve measured from the images |
| 3b | Schematic workflow with real thumbnails |
| 3c, row 1 | Real XCA |
| 3c, row 2 | Illustration: nnU-Net mask of the full-opacification frame moved by optical flow |
| 3c, row 3 | Image-derived contrast proxy inside that lumen |
| 4, all | Synthetic |
| 6a | Real XCA |
| 6b | Actual nnU-Net predictions, unedited |
| 6c | Illustration, same method as 3c row 2 |

## Methods

- **Contrast curve:** mean black-hat response (dark structures narrower than 41 px) in a fixed ROI, minus the pre-contrast mean, divided by the maximum. The ROI does not follow the vessel, so cardiac motion adds ripple.
- **Lumen transfer:** DIS optical flow between local-contrast images, Gaussian-smoothed (12 px). The check compares darkness under the moved centerline with darkness under shifted copies. A ratio of at least 1.5 counts as supported; this threshold is a pragmatic choice, not a validated one. Figure 6 stops if the check fails; Figure 3 draws the mask dashed.
- **Contrast occupancy:** `ln(mean background / mean lumen)` in a local window, with background taken 4-14 px outside the lumen. The noise floor is the 90th percentile of the same measurement on shifted lumen copies, pooled over `lumen.noise_floor_frames`.
- **Figure 4 metrics:** Dice = 2TP/(2TP+FP+FN); IoU = TP/(TP+FP+FN); clDice = harmonic mean of topology precision |S_P n V_L|/|S_P| and topology sensitivity |S_L n V_P|/|S_L|, with scikit-image skeletons. Components and paths use 8-connectivity. Paths are shortest paths on the skeleton graph. The script stops if Dice or IoU differ, if A disconnects, or if B's distal location is reachable.

## Limitations

- The videos are screen recordings that replay one cine. Times are recording times, not acquisition times, and many frames are duplicates.
- No ECG is available. Frames were matched by vessel shape and the position of a radiopaque lead, so cardiac phase is approximate.
- Gray values went through clinical display processing and video compression. They are not calibrated and not linear in contrast concentration.
- No expert annotation exists for these videos. The lumen masks are not ground truth.
- The nnU-Net also labels catheters, wires and leads. Figure 6b shows this unedited.
