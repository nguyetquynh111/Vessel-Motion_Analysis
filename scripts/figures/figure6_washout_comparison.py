#!/usr/bin/env python3
"""Figure 6: independent-frame nnU-Net output vs a flow-propagated lumen, at full opacification and washout.

Row b shows actual stored predictions. Row c is an illustration: the reference mask is moved by optical flow,
and the script refuses to overlay it if the image does not support the alignment.
"""
from __future__ import annotations

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

import common as c


def uncovered_centerline(lumen: np.ndarray, prediction: np.ndarray, tolerance: float) -> tuple[list, float]:
    """Centerline segments of `lumen` farther than `tolerance` px from `prediction`, and the uncovered fraction."""
    skeleton = skeletonize(lumen)
    missed = skeleton & (ndi.distance_transform_edt(~prediction) > tolerance)
    points = {tuple(p) for p in np.argwhere(missed)}
    segments = [[(x, y), (x + dx, y + dy)] for y, x in points
                for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)) if (y + dy, x + dx) in points]
    return segments, float(missed.sum() / skeleton.sum())


def main() -> None:
    cfg = c.load_config(__doc__)
    seq, opts, style, colors = cfg["sequence"], cfg["figure6"], cfg["style"], c.setup_style(cfg)
    phases, crop, zoom = ["full", "washout"], opts["crop"], opts["magnified_region"]
    frames, fps, _ = c.load_video(cfg, seq["case"])
    index = {p: seq["frames"][p] for p in phases}
    prediction = {p: c.load_prediction(cfg, seq["case"], index[p]) for p in phases}
    reference = c.reference_lumen(cfg)
    lumen, alignment, missed, fraction = {}, {}, {}, {}
    for p in phases:
        lumen[p], alignment[p] = c.propagate_lumen(cfg, frames, reference, index[p])
        if not alignment[p]["alignment_supported"]:
            raise RuntimeError(f"Alignment not supported for {p}: {alignment[p]}; choose another frame")
        missed[p], fraction[p] = uncovered_centerline(lumen[p], prediction[p], opts["coverage_tolerance_px"])

    W, H = opts["size_in"]
    canvas = c.Canvas((W, H))
    small, edge, pair, between = style["small_size"], 0.08, 0.05, 0.20
    pw = (W - 2 * edge - 2 * pair - between) / 4
    ph = pw * (crop[3] - crop[1]) / (crop[2] - crop[0])
    xs = {"full": edge, "washout": edge + 2 * pw + pair + between}
    for p in phases:
        center = xs[p] + pw + pair / 2
        canvas.text(center, 0.12, c.PHASE_NAMES[p], ha="center", weight="bold", size=style["title_size"])
        canvas.text(center, 0.27, f"frame {index[p]},  t = {index[p] / fps:.2f} s", ha="center", size=small)
    rows = [("Original XCA frames (real)", None),
            ("Independent frame segmentation (actual nnU-Net output, each frame alone)", prediction),
            ("Temporally propagated anatomical lumen (illustration: full-opacification mask moved by optical flow)", lumen)]
    y = 0.48
    for row, (title, masks) in enumerate(rows):
        canvas.heading(edge, y, "abc"[row], title, style)
        for p in phases:
            for k, view in enumerate((crop, zoom)):
                ax = canvas.axes(xs[p] + k * (pw + pair), y + 0.14, pw, ph)
                c.show_gray(ax, frames[index[p]], view, seq["display_range"])
                if masks is not None:
                    c.show_mask(ax, masks[p], view, colors["lumen"], alpha=0.40)
                    c.show_mask(ax, masks[p], view, None, "#7CC4F0")
                if row == 1 and missed[p]:
                    ax.add_collection(LineCollection(missed[p], colors=colors["error"], linewidths=[1.1, 2.2][k], capstyle="round", zorder=4))
                if k == 0:
                    ax.add_patch(Rectangle((zoom[0], zoom[1]), zoom[2] - zoom[0], zoom[3] - zoom[1], fill=False,
                                           ec="white", lw=0.8, zorder=5))
                else:
                    tip, (ox, oy) = opts["arrow_tip"][p], opts["arrow_offset"]
                    ax.annotate("", xy=tip, xytext=(tip[0] + ox, tip[1] + oy), zorder=6,
                                arrowprops=dict(arrowstyle="-|>", color="white", lw=1.4, mutation_scale=9))
        y += 0.14 + ph + 0.20
    handles = [Patch(fc=colors["lumen"], ec="#7CC4F0", alpha=0.75, label="Vessel mask"),
               Line2D([], [], color=colors["error"], lw=2, label="Propagated centerline (c) not covered by the nnU-Net mask")]
    canvas.fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 1 - (y - 0.04) / H), ncol=2, frameon=False,
                      fontsize=small, handlelength=1.5, columnspacing=1.6)
    if y + 0.05 > H:
        raise ValueError(f"figure6.size_in height must be at least {y + 0.05:.2f} in")

    c.export(cfg, canvas.fig, "figure6")
    c.update_json(c.out_dir(cfg) / "figure_metadata.json", "figure6", {
        "case": seq["case"], "selected_frames": {p: {"frame": index[p], "time_s": round(index[p] / fps, 3)} for p in phases},
        "crop": crop, "magnified_region": zoom, "display_range": seq["display_range"],
        "row_b": "stored raw per-frame nnU-Net v2 (2d, fold 0, trained on ICA_NJ_BinarySeg) predictions, unedited",
        "row_c": "illustration: nnU-Net mask of the full-opacification frame (left-main/LAD subtree) moved by DIS optical flow",
        "alignment": alignment, "coverage_tolerance_px": opts["coverage_tolerance_px"],
        "propagated_centerline_fraction_not_covered": {p: round(fraction[p], 3) for p in phases},
        "note": "No ground-truth annotation exists for this case; the uncovered fraction is descriptive, not an accuracy."})
    print("alignment ratio:", {p: alignment[p]["ratio"] for p in phases}, "uncovered:", fraction, "height needed", round(y + 0.05, 2))


if __name__ == "__main__":
    main()
