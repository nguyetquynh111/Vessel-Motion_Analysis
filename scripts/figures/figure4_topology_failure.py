#!/usr/bin/env python3
"""Figure 4: equal Dice/IoU, different topology. Fully synthetic; every number is computed."""
from __future__ import annotations

import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline
from skimage.morphology import skeletonize

import common as c

# name: (control points, proximal radius, distal radius). Children start on a parent control point.
TREE = {
    "main": ([(55, 95), (145, 78), (250, 125), (322, 230), (366, 340), (400, 440), (468, 525)], 15, 5),
    "D1": ([(250, 125), (340, 112), (430, 150), (510, 225), (575, 320)], 8, 3.2),
    "D1b": ([(430, 150), (500, 128), (560, 146), (605, 200)], 4.6, 3.0),
    "S1": ([(322, 230), (255, 275), (190, 350), (150, 445)], 7.5, 3),
    "S1b": ([(190, 350), (214, 420), (228, 500)], 4.2, 2.6),
    "D2": ([(366, 340), (448, 362), (520, 420), (560, 500)], 6, 3),
    "S2": ([(400, 440), (345, 480), (312, 535)], 4.2, 2.6),
}


def branch_curve(name: str) -> tuple[np.ndarray, np.ndarray]:
    points, r0, r1 = TREE[name]
    points = np.array(points, float)
    knots = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    t = np.linspace(0, knots[-1], int(knots[-1] * 3))
    return CubicSpline(knots, points)(t), np.linspace(r0, r1, len(t))


def make_reference(width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), bool)
    yy, xx = np.mgrid[:height, :width]
    for name in TREE:
        for (x, y), r in zip(*branch_curve(name)):
            x0, x1, y0, y1 = int(x - r - 2), int(x + r + 3), int(y - r - 2), int(y + r + 3)
            window = np.s_[max(y0, 0):y1, max(x0, 0):x1]
            mask[window] |= (xx[window] - x) ** 2 + (yy[window] - y) ** 2 <= r * r
    return mask


def cut_gap(reference, name, fraction) -> np.ndarray:
    """Remove every foreground pixel whose closest branch point lies in the given arc-length interval."""
    curve, radius = branch_curve(name)
    ys, xs = np.nonzero(reference)
    distance = np.linalg.norm(np.stack([xs, ys], 1)[:, None] - curve[None, ::3], axis=2)
    nearest = distance.argmin(1) * 3
    inside = (nearest >= fraction[0] * len(curve)) & (nearest <= fraction[1] * len(curve)) & \
             (distance.min(1) <= radius[nearest] + 1.5)
    result = reference.copy()
    result[ys[inside], xs[inside]] = False
    return result


def erode_boundary(reference, skeleton, count, patch_range, rng) -> np.ndarray:
    """Remove exactly `count` boundary pixels in small shallow patches, never touching the centerline."""
    depth = ndi.distance_transform_edt(reference)
    local_radius = ndi.maximum_filter(np.where(skeleton, depth, 0), size=31)
    allowed = reference & (depth <= 3.5) & (local_radius >= 6) & ~ndi.binary_dilation(skeleton, c.EIGHT, 2)
    edge = depth <= 1.0
    result, remaining = reference.copy(), count
    while remaining:
        pool = np.argwhere(allowed & result)
        starts = np.argwhere(allowed & result & edge)
        seed = starts[rng.integers(len(starts))]
        order = pool[np.argsort(((pool - seed) ** 2).sum(1), kind="stable")]
        patch = order[:min(remaining, int(rng.integers(*patch_range)))]
        trial = result.copy()
        trial[tuple(patch.T)] = False
        if ndi.label(trial, c.EIGHT)[1] == 1:
            result, remaining = trial, remaining - len(patch)
    return result


def metrics(prediction, reference) -> dict:
    tp = int((prediction & reference).sum())
    fp, fn = int((prediction & ~reference).sum()), int((~prediction & reference).sum())
    sp, sr = skeletonize(prediction), skeletonize(reference)
    precision = float((sp & reference).sum() / sp.sum())      # Tprec(S_P, V_L)
    sensitivity = float((sr & prediction).sum() / sr.sum())   # Tsens(S_L, V_P)
    return {
        "true_positive_px": tp, "false_positive_px": fp, "false_negative_px": fn,
        "dice": 2 * tp / (2 * tp + fp + fn), "iou": tp / (tp + fp + fn),
        "topology_precision": precision, "topology_sensitivity": sensitivity,
        "cldice": 2 * precision * sensitivity / (precision + sensitivity),
        "connected_components": int(ndi.label(prediction, c.EIGHT)[1]),
    }


def sampling_path(mask, start, end, tolerance) -> dict:
    """Shortest 8-connected centerline path from start to end; the reachable part if end is cut off."""
    nodes = [tuple(p) for p in np.argwhere(skeletonize(mask))]
    present, graph = set(nodes), nx.Graph()
    graph.add_nodes_from(nodes)
    for y, x in nodes:
        for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
            if (y + dy, x + dx) in present:
                graph.add_edge((y, x), (y + dy, x + dx), weight=float(np.hypot(dy, dx)))
    array = np.array(nodes)

    def snap(point):
        distance = np.linalg.norm(array - np.array(point)[::-1], axis=1)
        return nodes[int(distance.argmin())] if distance.min() <= tolerance else None

    source, target = snap(start), snap(end)
    if source is None:
        raise RuntimeError("Proximal reference location is not on the centerline")
    reachable = target is not None and nx.has_path(graph, source, target)
    component = nx.node_connected_component(graph, source)
    return {"graph": graph, "source": source, "target": target, "reachable": reachable, "component": component,
            "path": np.array(nx.shortest_path(graph, source, target, "weight")) if reachable else None}


def main() -> None:
    cfg = c.load_config(__doc__)
    opts, style, colors = cfg["figure4"], cfg["style"], c.setup_style(cfg)
    width, height = opts["canvas"]
    reference = make_reference(width, height)
    skeleton = skeletonize(reference)
    prediction_b = cut_gap(reference, opts["gap_branch"], opts["gap_fraction"])
    removed = int((reference & ~prediction_b).sum())
    prediction_a = erode_boundary(reference, skeleton, removed, opts["patch_px"], np.random.default_rng(opts["seed"]))

    start, end = TREE["main"][0][0], TREE[opts["gap_branch"]][0][-1]
    masks = {"reference": reference, "prediction_a": prediction_a, "prediction_b": prediction_b}
    results = {k: metrics(m, reference) for k, m in masks.items()}
    paths = {k: sampling_path(m, start, end, opts["endpoint_tolerance_px"]) for k, m in masks.items()}
    for key in masks:
        results[key]["distal_endpoint_reachable"] = paths[key]["reachable"]
        if paths[key]["reachable"]:
            steps = np.linalg.norm(np.diff(paths[key]["path"], axis=0), axis=1)
            results[key]["sampling_path_length_px"] = round(float(steps.sum()), 1)

    a, b = results["prediction_a"], results["prediction_b"]
    checks = {
        "reference_is_connected": results["reference"]["connected_components"] == 1,
        "same_removed_pixel_count": a["false_negative_px"] == b["false_negative_px"] == removed > 0,
        "no_false_positives": a["false_positive_px"] == b["false_positive_px"] == 0,
        "identical_dice_and_iou": a["dice"] == b["dice"] and a["iou"] == b["iou"],
        "a_connected_and_reachable": a["connected_components"] == 1 and paths["prediction_a"]["reachable"],
        "b_split_and_unreachable": b["connected_components"] == 2 and not paths["prediction_b"]["reachable"],
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError(f"Figure 4 validation failed: {failed}")

    # B has no path, so draw only the part of the reference route that its own centerline still supports.
    route = paths["reference"]["path"]
    reachable_nodes = np.array(sorted(paths["prediction_b"]["component"]))
    still = np.array([np.abs(reachable_nodes - p).max(1).min() <= 1 for p in route])
    last = len(route) if still.all() else int(np.argmin(still))
    partial_end = reachable_nodes[np.linalg.norm(reachable_nodes - route[last - 1], axis=1).argmin()]
    partial = np.array(path_to(paths["prediction_b"], tuple(partial_end)))

    # ------------------------------------------------------------ layout (inches)
    W, H = opts["size_in"]
    canvas = c.Canvas((W, H))
    left, gap = 0.08, 0.14
    pw = (W - 2 * left - 2 * gap) / 3
    ph = pw * height / width
    titles = ["Synthetic reference", "Prediction A: boundary error", "Prediction B: connectivity error"]
    gx = branch_curve(opts["gap_branch"])[0]
    gx, gy = gx[int(np.mean(opts["gap_fraction"]) * len(gx))]
    gs = opts["gap_inset_size"]
    if opts["boundary_inset"] == "auto":  # window of the widest vessel part holding most of A's errors
        thick = ndi.maximum_filter(np.where(skeleton, ndi.distance_transform_edt(reference), 0), size=41) >= 8
        density = ndi.uniform_filter((reference & ~prediction_a & thick).astype(float), gs * 0.8)
        cy, cx = np.unravel_index(density.argmax(), density.shape)
        bx, by, bs = cx - gs / 2, cy - gs / 2, gs
    else:
        bx, by, bs = opts["boundary_inset"]
    insets = [("boundary", (bx, by, bs)), ("thin branch", (gx - gs / 2, gy - gs / 2, gs))]
    y_mask, y_center = 0.44, 0.44 + ph + 0.28
    y_inset = y_center + ph + 0.28
    iw = (pw - 0.08) / 2
    y_metric = y_inset + iw + 0.16

    def draw(ax, key, centerline, zoom=False):
        mask = masks[key]
        ax.imshow(np.where(mask[..., None], to_rgb(colors["lumen_light" if centerline or zoom else "lumen"]), 1.0),
                  interpolation="nearest", aspect="auto")
        lost = reference & ~mask
        if lost.any():
            ax.imshow(np.dstack([np.ones_like(lost)[..., None] * np.array(to_rgb(colors["error"])), lost.astype(float)]),
                      interpolation="nearest", aspect="auto")
        if centerline:
            scale = 1.6 if zoom else 1.0
            ax.add_collection(LineCollection([[u[::-1], v[::-1]] for u, v in paths[key]["graph"].edges],
                                             colors=colors["ink"], linewidths=0.6 * scale, capstyle="round"))
            line = paths[key]["path"] if paths[key]["reachable"] else partial
            ax.plot(line[:, 1], line[:, 0], color=colors["path"], lw=1.8 * scale, solid_capstyle="round")
            ax.plot(*start, "o", ms=5, mfc="white", mec=colors["path"], mew=1.3)
            if paths[key]["reachable"]:
                ax.plot(*end, "o", ms=5, mfc=colors["path"], mec=colors["path"])
            else:
                ax.plot(*end, "X", ms=6.5, mfc=colors["error"], mec="white", mew=0.6)
        ax.set_xlim(-.5, width - .5), ax.set_ylim(height - .5, -.5)

    for col, key in enumerate(masks):
        x = left + col * (pw + gap)
        canvas.heading(x, 0.15, "abc"[col], titles[col], style)
        for y, centerline in ((y_mask, False), (y_center, True)):
            ax = canvas.axes(x, y, pw, ph)
            draw(ax, key, centerline)
            if not centerline:
                for number, (_, (ix, iy, size)) in enumerate(insets, 1):
                    ax.add_patch(Rectangle((ix, iy), size, size, fill=False, ec=colors["muted"], lw=0.8))
                    ax.text(ix + size / 2, iy - 5, str(number), size=style["small_size"], color=colors["muted"],
                            va="bottom", ha="center", weight="bold")
        for number, (_, (ix, iy, size)) in enumerate(insets, 1):
            ax = canvas.axes(x + (number - 1) * (iw + 0.08), y_inset, iw, iw)
            draw(ax, key, True, zoom=True)
            ax.set_xlim(ix, ix + size), ax.set_ylim(iy + size, iy)
            ax.text(0.04, 0.05, str(number), transform=ax.transAxes, va="bottom", size=style["font_size"],
                    color=colors["muted"], weight="bold")
        r = results[key]
        rows = [("Pixels removed", f"{r['false_negative_px']}"), ("Dice", f"{r['dice']:.4f}"), ("IoU", f"{r['iou']:.4f}"),
                ("clDice", f"{r['cldice']:.4f}"), ("Connected components", f"{r['connected_components']}"),
                ("Distal location reachable", "Yes" if r["distal_endpoint_reachable"] else "No")]
        for i, (name, value) in enumerate(rows):
            differs = key == "prediction_b" and i >= 3
            yy = y_metric + i * 0.155
            canvas.text(x + 0.03, yy, name)
            canvas.text(x + pw - 0.05, yy, value, ha="right", weight="bold" if i >= 1 else "normal",
                        color=colors["error"] if differs else colors["ink"])
    canvas.text(left, y_mask - 0.07, "Binary mask", size=style["small_size"], color=colors["muted"])
    canvas.text(left, y_center - 0.09, "Extracted centerline and sampling path", size=style["small_size"], color=colors["muted"])
    canvas.text(left, y_inset - 0.09, "Magnified regions 1 and 2", size=style["small_size"], color=colors["muted"])
    handles = [
        Patch(fc=colors["lumen"], label="Vessel mask"), Patch(fc=colors["error"], label="Removed pixels"),
        Line2D([], [], color=colors["ink"], lw=1, label="Centerline"),
        Line2D([], [], color=colors["path"], lw=2, label="Sampling path"),
        Line2D([], [], ls="", marker="o", mfc="white", mec=colors["path"], mew=1.3, ms=5, label="Proximal start"),
        Line2D([], [], ls="", marker="o", color=colors["path"], ms=5, label="Distal location"),
        Line2D([], [], ls="", marker="X", mfc=colors["error"], mec="white", ms=7, label="Distal location, unreachable"),
    ]
    canvas.fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=style["small_size"],
                      bbox_to_anchor=(0.5, 0.17 / H), handlelength=1.3, columnspacing=1.0, handletextpad=0.5)

    c.export(cfg, canvas.fig, "figure4")
    folder = c.out_dir(cfg)
    c.update_json(folder / "figure_metrics.json", "figure4", {
        "connectivity": "8-connected foreground", "reference_foreground_px": int(reference.sum()),
        "seed": opts["seed"], "results": results, "checks": checks})
    c.update_json(folder / "figure_metadata.json", "figure4", {
        "data_type": "synthetic", "canvas_px": [width, height], "gap_branch": opts["gap_branch"],
        "panels": "all panels synthetic; metrics and paths computed from the masks shown"})
    for key, r in results.items():
        print(key, {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()})


def path_to(info: dict, end) -> list:
    return nx.shortest_path(info["graph"], info["source"], end, "weight")


if __name__ == "__main__":
    main()
