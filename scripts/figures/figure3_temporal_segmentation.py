#!/usr/bin/env python3
"""Figure 3: injection timeline, keyframe vs temporal workflow, anatomical lumen vs contrast occupancy."""
from __future__ import annotations

import cv2
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

import common as c


def main() -> None:
    cfg = c.load_config(__doc__)
    seq, opts, style, colors = cfg["sequence"], cfg["figure3"], cfg["style"], c.setup_style(cfg)
    frames, fps, _ = c.load_video(cfg, seq["case"])
    first, last, crop, window = seq["first_frame"], seq["last_frame"], opts["crop"], seq["display_range"]
    index = c.selected_frames(cfg)  # one entry per displayed frame; a phase may have several
    phases = list(index)

    # ------------------------------------------------------------ measurements
    threshold = cfg["inspection"]["duplicate_threshold"]
    distinct = [first + i for i in c.distinct_frames(frames[first:last + 1], threshold)]
    raw = c.roi_signal(frames[distinct], seq["signal_roi"], seq["blackhat_kernel_px"])
    b0, b1 = seq["baseline_frames"]
    signal = raw - np.mean([v for i, v in zip(distinct, raw) if b0 <= i <= b1])
    signal = signal / signal.max()
    grid, width = np.arange(first, last + 1), seq["curve_smoothing_frames"]
    dense = np.interp(grid, distinct, signal)
    smooth = np.array([dense[max(0, k - width // 2):k + width // 2 + 1].mean() for k in range(len(dense))])
    reference = c.reference_lumen(cfg)
    lumens, alignment = {}, {}
    for p in phases:
        lumens[p], alignment[p] = c.propagate_lumen(cfg, frames, reference, index[p])
    floor_lumens = {i: c.propagate_lumen(cfg, frames, reference, i)[0] for i in cfg["lumen"]["noise_floor_frames"]}
    floor = c.contrast_noise_floor(cfg, frames, floor_lumens)
    contrast = {p: c.local_contrast(cfg, frames[index[p]], lumens[p]) for p in phases}

    # ------------------------------------------------------------ layout (inches)
    W, H = opts["size_in"]
    canvas = c.Canvas((W, H))
    small, muted = style["small_size"], colors["muted"]
    left, right, gap, n = 1.0, 0.10, 0.08, len(phases)
    aspect = (crop[3] - crop[1]) / (crop[2] - crop[0])
    cw = (W - left - right - 3 * gap) / 4  # same panel size with three or four frames
    gap = (W - left - right - n * cw) / (n - 1)
    ch, span = cw * aspect, n * cw + (n - 1) * gap
    cols = [left + i * (cw + gap) for i in range(n)]

    # Panel a: real frames and measured curve
    canvas.heading(0.06, 0.14, "a", "Contrast injection timeline of a de-identified XCA sequence", style)
    ya = 0.62
    for p, x in zip(phases, cols):
        canvas.text(x + cw / 2, 0.51, f"frame {index[p]},  t = {index[p] / fps:.2f} s", ha="center", size=small)
        c.show_gray(canvas.axes(x, ya, cw, ch), frames[index[p]], crop, window)
    for phase in c.PHASES:  # one heading per phase; a bracket joins several frames of the same phase
        xs = [x for p, x in zip(phases, cols) if c.phase_of(p) == phase]
        x0, x1 = xs[0], xs[-1] + cw
        canvas.text((x0 + x1) / 2, 0.36, c.PHASE_NAMES[phase], ha="center", weight="bold")
        if len(xs) > 1:
            canvas.fig.add_artist(Line2D([x0 / W, x0 / W, x1 / W, x1 / W], [1 - y / H for y in (0.46, 0.43, 0.43, 0.46)],
                                         color=colors["ink"], lw=0.7))
    canvas.text(0.06, ya + ch / 2, "XCA frame", weight="bold")

    yc, hc = ya + ch + 0.14, 0.78
    ax = canvas.axes(left, yc, span, hc, frame=True)
    low = min(-0.12, float(signal.min()) - 0.05)
    for k, p in enumerate(c.PHASES):
        s0, s1 = seq["phase_spans"][p]
        ax.axvspan(s0, s1, color=["#F4F4F4", "#E4E4E4"][k % 2], lw=0, zorder=0)
        ax.text((s0 + s1) / 2, 1.28, c.PHASE_NAMES[p], ha="center", va="center", size=small, color=muted)
    ax.plot(distinct, signal, color=colors["contrast"], lw=0.6, alpha=0.6, zorder=3, label="per image")
    ax.plot(grid, smooth, color=colors["contrast"], lw=1.6, zorder=3, label="moving average (about one cardiac cycle)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, -0.23), ncol=2, frameon=False, fontsize=small, borderpad=0,
              borderaxespad=0, handlelength=1.4, columnspacing=1.2)
    for p in phases:
        ax.plot([index[p]] * 2, [low, 1.12], color=colors["ink"], lw=0.6, ls=":", zorder=2)
        ax.plot(index[p], smooth[index[p] - first], "o", ms=4.5, mfc="white", mec=colors["contrast"],
                mew=1.3, zorder=4)
    ax.axhline(0, color=colors["grid"], lw=0.6, zorder=1)
    ax.set_xlim(first, last), ax.set_ylim(low, 1.42), ax.set_yticks([0, 0.5, 1])
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0, -0.23, "Recording frame index", transform=ax.transAxes, va="top")
    canvas.text(0.06, yc + hc / 2, "Contrast\nsignal", weight="bold", va="bottom", linespacing=1.1)
    canvas.text(0.06, yc + hc / 2 + 0.06, "image-derived\nintensity proxy,\nnormalized", va="top", size=small, color=muted, linespacing=1.15)

    # Panel b: conceptual workflows on the same horizontal axis
    yb = yc + hc + 0.50
    canvas.heading(0.06, yb, "b", "Segmentation workflows on the same timeline (conceptual)", style)
    overlay = canvas.fig.add_axes([0, 0, 1, 1], zorder=5)
    overlay.set_xlim(0, W), overlay.set_ylim(H, 0), overlay.axis("off")

    def to_x(frame):
        return left + span * (frame - first) / (last - first)

    def strip(y, height, s0, s1):
        overlay.add_patch(Rectangle((left, y), span, height, fc="white", ec=muted, lw=0.6))
        overlay.add_patch(Rectangle((to_x(s0), y), to_x(s1) - to_x(s0), height, fc=colors["lumen_light"], ec="none"))
        for i in distinct:
            overlay.plot([to_x(i)] * 2, [y, y + height], color=muted, lw=0.35)

    def thumb(x, y, frame, size):
        c.show_gray(canvas.axes(x, y, size, size * aspect), frames[frame], crop, window)

    def box(x, y, w, h, text):
        overlay.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=colors["block"],
                                         ec=muted, lw=0.7))
        overlay.text(x + w / 2, y + h / 2, text, ha="center", va="center", size=small, linespacing=1.15)

    def arrow(p0, p1, both=False, color=colors["ink"]):
        overlay.add_patch(FancyArrowPatch(p0, p1, arrowstyle="<|-|>" if both else "-|>", mutation_scale=6, lw=0.8,
                                          color=color, shrinkA=0, shrinkB=0))

    ts, sh = 0.44, 0.10
    th = ts * aspect
    key_y = yb + 0.20
    strip(key_y, sh, *opts["keyframe_span"])
    center = to_x(index["full"])
    tx, ty = center - ts / 2, key_y + sh + 0.12
    mid = ty + th / 2
    thumb(tx, ty, index["full"], ts)
    arrow((center, key_y + sh), (center, ty))
    bx, bw, bh = tx + ts + 0.25, 1.15, 0.32
    box(bx, mid - bh / 2, bw, bh, "Single-frame\nsegmentation")
    arrow((tx + ts + 0.02, mid), (bx, mid))
    box(bx + bw + 0.25, mid - bh / 2, 1.3, bh, "Lumen mask at the\nselected frame(s) only")
    arrow((bx + bw, mid), (bx + bw + 0.25, mid))
    overlay.text(left, mid, "Frames outside the\nshaded window may\nnot be segmented", va="center", size=small, color=muted,
                 linespacing=1.15)
    canvas.text(0.06, mid - 0.05, "Keyframe-\nbased", weight="bold", linespacing=1.1)

    tmp_y = ty + th + 0.17
    strip(tmp_y, sh, seq["phase_spans"][phases[0]][0], last)
    ty2 = tmp_y + sh + 0.12
    centers = [min(max(to_x(index[p]), left + ts / 2), left + span - ts / 2) for p in phases]
    by, bh = ty2 + th + 0.13, 0.20
    for p, x in zip(phases, centers):
        thumb(x - ts / 2, ty2, index[p], ts)
        arrow((x, tmp_y + sh), (x, ty2))
        arrow((x, ty2 + th + 0.01), (x, by))
    for x0, x1 in zip(centers[:-1], centers[1:]):
        arrow((x0 + ts / 2 + 0.04, ty2 + th / 2), (x1 - ts / 2 - 0.04, ty2 + th / 2), both=True, color=colors["lumen"])
    box(left, by, span, bh, "Temporal correspondence or memory across neighboring frames")
    arrow((left + span / 2, by + bh), (left + span / 2, by + bh + 0.12))
    box(left, by + bh + 0.12, span, bh, "Lumen masks at multiple frames, encouraged to be anatomically consistent")
    canvas.text(0.06, ty2 + th / 2 - 0.08, "Temporal", weight="bold")
    canvas.text(0.06, ty2 + th / 2 - 0.01, "coverage varies\nby method", va="top", size=small, color=muted, linespacing=1.15)

    # Panel c: two representations of the same frames
    yp = by + 2 * bh + 0.12 + 0.22
    canvas.heading(0.06, yp, "c", "Two representation objectives for the same frames", style)
    size = cw * opts["panel_c_scale"]
    rh, y1, vgap = size * aspect, yp + 0.18, 0.06
    cmap, norm = c.contrast_cmap(), Normalize(floor, cfg["lumen"]["contrast_display_max"])
    for p, x in zip(phases, cols):
        x += (cw - size) / 2
        supported = alignment[p]["alignment_supported"]
        c.show_gray(canvas.axes(x, y1, size, rh), frames[index[p]], crop, window)
        c.show_mask(canvas.axes(x, y1 + rh + vgap, size, rh), lumens[p], crop,
                    colors["lumen"] if supported else colors["lumen_light"], colors["lumen"], dashed=not supported)
        ax = canvas.axes(x, y1 + 2 * (rh + vgap), size, rh)
        c.show_mask(ax, lumens[p], crop, "#EDEDED", "#9A9A9A")
        values = np.nan_to_num(contrast[p], nan=-1)
        ax.imshow(np.ma.masked_where(values <= floor, values), cmap=cmap, norm=norm, interpolation="nearest", aspect="auto", zorder=3)
        ax.set_xlim(crop[0], crop[2]), ax.set_ylim(crop[3], crop[1])
    labels = [("XCA frame", ""), ("Anatomical\nlumen", "Illustrative reference\nmask propagated\nusing optical flow"),
              ("Contrast\noccupancy", "Image-derived\ncontrast proxy\nwithin the lumen")]
    for row, (head, sub) in enumerate(labels):
        yy = y1 + row * (rh + vgap) + rh / 2
        canvas.text(0.06, yy - 0.08, head, weight="bold", va="bottom", linespacing=1.1)
        canvas.text(0.06, yy - 0.02, sub, va="top", size=small, color=muted, linespacing=1.15)

    yl = y1 + 3 * rh + 2 * vgap + 0.15
    handles = [Patch(fc=colors["lumen"], label="Lumen, alignment supported"),
               Patch(fc=colors["lumen_light"], ec=colors["lumen"], ls="--", label="Lumen, position unverified"),
               Patch(fc="#EDEDED", ec="#9A9A9A", label="Signal below noise floor")]
    if all(a["alignment_supported"] for a in alignment.values()):
        del handles[1]  # no unverified lumen is shown
    canvas.fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.06 / W, 1 - yl / H), ncol=len(handles), frameon=False,
                      fontsize=small, handlelength=1.3, columnspacing=1.0, handletextpad=0.4, borderaxespad=0, borderpad=0)
    bar_x, bar_w, bar_y = W - 1.15, 0.95, yl + 0.31  # leaves room for the stacked fraction above the bar
    bar = canvas.axes(bar_x, bar_y, bar_w, 0.08, frame=True)
    top = cfg["lumen"]["contrast_display_max"]
    canvas.fig.colorbar(ScalarMappable(norm, cmap), cax=bar, orientation="horizontal", ticks=[floor, top], format="%.2f")
    bar.tick_params(length=2, pad=1)
    # The empty superscript is an invisible spacer that keeps the denominator off the fraction bar.
    canvas.text(bar_x + bar_w / 2, bar_y - 0.05, r'$\ln\left(\frac{I_{\mathrm{bg}}}{I_{\mathrm{lumen}}^{\,}}\right)$', ha="center",
                va="bottom", size=opts["formula_size"])
    needed = bar_y + 0.28
    if needed > H:
        raise ValueError(f"figure3.size_in height must be at least {needed:.2f} in")

    # ------------------------------------------------------------ export
    c.export(cfg, canvas.fig, "figure3")
    folder, frames_dir = c.out_dir(cfg), c.out_dir(cfg, "selected_frames")
    for p in phases:
        cv2.imwrite(str(frames_dir / f"{seq['case']}_{c.phase_of(p)}_frame{index[p]:04d}.png"), frames[index[p]])
    selection = {p: {"frame": index[p], "time_s": round(index[p] / fps, 3)} for p in phases}
    c.update_json(frames_dir / "selected_frames.json", seq["case"], selection)
    above = {p: round(float((contrast[p][lumens[p]] > floor).mean()), 3) for p in phases}
    c.update_json(folder / "figure_metadata.json", "figure3", {
        "case": seq["case"], "fps": fps, "selected_frames": selection,
        "phase_spans": {p: seq["phase_spans"][p] for p in c.PHASES}, "crop": crop, "display_range": window,
        "contrast_curve": {
            "method": "mean black-hat response in signal_roi, pre-contrast baseline subtracted, divided by its maximum",
            "smoothing_frames": width,
            "roi": seq["signal_roi"], "kernel_px": seq["blackhat_kernel_px"], "baseline_frames": seq["baseline_frames"],
            "frames": distinct, "values": [round(float(v), 4) for v in signal]},
        "lumen": {"reference": "nnU-Net prediction on the full-opacification frame, left-main/LAD subtree",
                  "transfer": "smoothed DIS optical flow (illustrative, no ground truth)", "alignment": alignment},
        "contrast_occupancy": {"method": "ln(local background / lumen intensity), uncalibrated",
                               "noise_floor": round(floor, 4), "noise_floor_frames": list(floor_lumens), "fraction_of_lumen_above_floor": above},
        "panels": {"a": "real XCA and image-derived curve", "b": "conceptual workflow with real thumbnails",
                   "c_row1": "real XCA", "c_row2": "illustrative flow-propagated mask", "c_row3": "image-derived proxy"}})
    print("alignment:", {p: (a["ratio"], a["alignment_supported"]) for p, a in alignment.items()})
    print(f"noise floor {floor:.3f}; lumen fraction above it: {above}; height needed {needed:.2f} in")


if __name__ == "__main__":
    main()
