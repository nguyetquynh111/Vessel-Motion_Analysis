#!/usr/bin/env python3
"""Run every figure script, write captions, and validate the exported files."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

import common as c

SCRIPTS = ["figure3_temporal_segmentation.py", "figure4_topology_failure.py", "figure6_washout_comparison.py"]


def write_captions(cfg: dict, meta: dict, metrics: dict) -> None:
    f3, f6, r = meta["figure3"], meta["figure6"], metrics["figure4"]["results"]
    frame = c.selected_frames(cfg)
    a, b = r["prediction_a"], r["prediction_b"]
    by_phase = {p: [str(i) for key, i in frame.items() if c.phase_of(key) == p] for p in c.PHASES}
    parts = [f"{c.PHASE_NAMES[p].lower()} (frame{'s' if len(v) > 1 else ''} {' and '.join(v)})" for p, v in by_phase.items()]
    phase_text = ", ".join(parts[:-1]) + " and " + parts[-1]
    unverified = [f"frame {frame[p]}" for p, v in f3["lumen"]["alignment"].items() if not v["alignment_supported"]]
    dashed = (f" The position is unverified (dashed) for {' and '.join(unverified)}, where too little contrast remains to "
              "check alignment.") if unverified else ""
    text = f"""Figure 3. Injection timeline, segmentation workflows and representation objectives.
(a) De-identified X-ray coronary angiography frames from one injection showing {phase_text}, with identical cropping and grayscale display. The curve is an image-derived intensity proxy: the mean black-hat response in a fixed region over the left anterior descending territory, relative to the pre-contrast baseline and normalized to its maximum. Thin line, individual images; thick line, moving average over about one cardiac cycle. It is not a calibrated contrast concentration. Times refer to the screen recording. Phase boundaries were set by visual review. (b) Conceptual comparison of keyframe-based and temporal segmentation workflows; tick marks are distinct images and shading marks the frames used. Temporal methods differ in how much of the sequence they cover. (c) Anatomical lumen and contrast occupancy for the same frames. The lumen (blue) is an automatic segmentation of the left main and left anterior descending subtree at full opacification, moved to the other frames by optical flow; it is illustrative and not anatomical ground truth.{dashed} During inflow, segments not yet filled likewise cannot be checked against the image. Contrast occupancy (orange) is the local log ratio of background to lumen intensity; gray marks lumen where this signal does not exceed the noise floor. Lumen persistence does not imply that contrast remains present.

Figure 4. Topology failure despite identical overlap scores (synthetic example).
Synthetic vessel masks with identical Dice ({a['dice']:.4f}) and IoU ({a['iou']:.4f}) but different branch connectivity and centerline sampling paths. (a) Reference. (b) Prediction A: {a['false_negative_px']} foreground pixels removed along vessel boundaries; the tree stays connected and the distal location remains reachable (clDice {a['cldice']:.4f}). (c) Prediction B: the same number of pixels removed from one thin branch; the gap splits the mask into {b['connected_components']} components and interrupts the sampling path (clDice {b['cldice']:.4f}). Components and paths use 8-connectivity. The clDice difference is small because the gap is a small share of the total centerline length, although the distal branch is lost for sampling. Motivated by Shit et al. (2021), doi:10.1109/CVPR46437.2021.01629. This synthetic example is for illustrative purposes only. All metrics were computed from the masks shown.

Figure 6. Vessel representations during full opacification and washout.
De-identified X-ray coronary angiography frames {f6['selected_frames']['full']['frame']} (full opacification) and {f6['selected_frames']['washout']['frame']} (washout) from the sequence in Figure 3, with identical cropping and grayscale display. Right panels magnify the boxed region; arrows mark the same segment of the left anterior descending artery. (a) Original frames. (b) Unedited output of a 2D nnU-Net applied to each frame independently. At washout the arrowed segment is missing although it remains faintly visible, and several side branches are lost; red marks where the centerline from (c) is not covered. The network also labels the catheter and other radiopaque devices. (c) Illustration of temporal information: the left main and left anterior descending subtree segmented at full opacification is moved to the washout frame by optical flow. This is not the output of a temporal segmentation model. The persistent mask shows expected anatomy, not the presence of contrast, which must be assessed from the image. No reference annotation was available; this single example is not a model evaluation.
"""
    (c.out_dir(cfg) / "figure_captions.txt").write_text(text)


def validate(cfg: dict, meta: dict, metrics: dict) -> dict:
    folder = c.out_dir(cfg)
    names = ["figure3", "figure4", "figure6"]
    f3, f6 = meta["figure3"], meta["figure6"]
    order = [f3["selected_frames"][key]["frame"] for key in c.selected_frames(cfg)]
    stems = {c.video_path(cfg, case).stem.encode() for case in cfg["cases"]} | {str(c.ROOT).encode()}
    exported = [p for p in folder.rglob("*") if p.is_file()]
    dpi = {n: round(Image.open(folder / f"{n}.png").info["dpi"][0]) for n in names}
    return {
        "all_formats_exist": all((folder / f"{n}.{e}").stat().st_size > 0 for n in names for e in ("pdf", "svg", "png")),
        "png_resolution": all(v == cfg["style"]["png_dpi"] for v in dpi.values()),
        "phases_in_order": order == sorted(order),
        "figures_3_and_6_share_sequence_and_frames": f3["case"] == f6["case"] and all(
            f3["selected_frames"][p] == v for p, v in f6["selected_frames"].items()),
        "same_gray_window": f3["display_range"] == f6["display_range"],
        "figure4_checks": all(metrics["figure4"]["checks"].values()),
        "no_source_names_or_paths_in_exports": not any(s in p.read_bytes() or s in p.name.encode() for p in exported for s in stems),
    }


def main() -> None:
    Image.MAX_IMAGE_PIXELS = None
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=c.HERE / "figure_config.json")
    parser.add_argument("--inspect", action="store_true", help="also rebuild contact sheets and candidate frames")
    args = parser.parse_args()
    for script in (["inspect_videos.py"] if args.inspect else []) + SCRIPTS:
        print(f"== {script}", flush=True)
        subprocess.run([sys.executable, str(c.HERE / script), "--config", str(args.config.resolve())], check=True)
    cfg = json.loads(args.config.read_text())
    folder = c.out_dir(cfg)
    meta = json.loads((folder / "figure_metadata.json").read_text())
    metrics = json.loads((folder / "figure_metrics.json").read_text())
    write_captions(cfg, meta, metrics)
    checks = validate(cfg, meta, metrics)
    c.update_json(folder / "figure_metadata.json", "validation", checks)
    print(json.dumps(checks, indent=2))
    if not all(checks.values()):
        sys.exit("Validation failed")


if __name__ == "__main__":
    main()
