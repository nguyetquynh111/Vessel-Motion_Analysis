#!/usr/bin/env python3
"""Centerline markers + bifurcation tracking + contrast density per bifurcation.

1) nnU-Net segments every frame (or --masks-dir reuses existing 0/255 PNG masks).
2) Each mask is skeletonized, short terminal spurs are pruned, and circular
   markers are placed along the centerline every --spacing pixels.
3) Reference frame t = frame with the largest vessel (mask) area. Every bifurcation
   (junction with exactly 3 non-spur branches) on t becomes a candidate; the
   platform lets the user choose which ones to show. Bifurcations are detected
   only on t, where the tree is best filled: per-frame junction detection is too
   unstable to re-identify points frame after frame.
4) Tracking covers frames t-3 (--frames-before) .. last frame, one frame at a time
   outwards from t:
   - predict with RAFT flow between consecutive frames;
   - snap: to a junction detected in the new frame within --junction-snap px
     (one-to-one, Hungarian), else to the nearest centerline pixel within
     --centerline-snap px, else keep the prediction.
   State per frame: 2 = on a junction, 1 = on the centerline, 0 = interpolated.
5) Density (main): sum density = sum of (255 - I) over a disk of --roi-radius px
   around the bifurcation on the raw grayscale (darker = more contrast).
   Also kept for reference: optical density OD = ln(I_background / I)
   (I_background = morphological closing) averaged at the bifurcation and at
   3 points on each branch (markers 2-4, i.e. 10-20 px from the junction).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import infer_restore_full_component as base  # re-enters the conda env if needed

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from skimage.morphology import skeletonize

K3 = np.ones((3, 3), np.uint8)
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
BRANCHES = 3


# ----------------------------------------------------------------------------- args

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Input angiography MP4")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--masks-dir", help="Reuse per-frame masks (000000.png ...) instead of running nnU-Net")
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--reference-frame", type=int, help="Override t (default: largest vessel area)")
    parser.add_argument("--frames-before", type=int, default=3, help="Tracking starts at t - this")
    parser.add_argument("--spacing", type=float, default=5.0, help="Centerline marker spacing (px)")
    parser.add_argument("--branch-markers", default="2,3,4", help="Marker indices along each branch for branch density")
    parser.add_argument("--min-branch", type=int, default=15, help="Terminal branches shorter than this are spurs (px)")
    parser.add_argument("--min-component-area", type=int, default=64)
    parser.add_argument("--max-hole-area", type=int, default=64)
    parser.add_argument("--max-candidates", type=int, default=150)
    parser.add_argument("--min-separation", type=float, default=8.0, help="Candidates closer than this are merged (px)")
    parser.add_argument("--junction-snap", type=float, default=12.0, help="Max distance prediction -> detected junction")
    parser.add_argument("--centerline-snap", type=float, default=8.0, help="Max distance prediction -> centerline")
    parser.add_argument("--roi-radius", type=int, default=20, help="Disk radius for the sum density ROI (px)")
    parser.add_argument("--junction-radius", type=int, default=6, help="Disk radius for OD at the bifurcation (px)")
    parser.add_argument("--sample-radius", type=int, default=3, help="Disk radius for OD on branch points (px)")
    parser.add_argument("--background-kernel", type=int, default=31, help="Closing kernel, wider than any vessel (px)")
    parser.add_argument("--raft-iterations", type=int, default=20)
    parser.add_argument("--raft-batch-size", type=int, default=4)
    parser.add_argument("--flow-scale", type=float, default=1.0, help="Downscale frames for RAFT (e.g. 0.5)")
    parser.add_argument("--raft-checkpoint", help="Override denver/RAFT/models/raft-things.pth")
    # consumed by base.run_nnunet
    parser.add_argument("--disable-tta", action="store_true")
    parser.add_argument("--reuse-cache", action="store_true")
    parser.add_argument("--keep-intermediate", action="store_true")
    args = parser.parse_args()
    args.branch_offsets = [int(v) * args.spacing for v in args.branch_markers.split(",")]
    return args


# ------------------------------------------------------------------------ skeleton

@dataclass
class Junction:
    centre: np.ndarray                 # (2,) x, y
    widths: np.ndarray                 # (3,) vessel radius on each branch (px)
    samples: np.ndarray                # (3, K, 2) points on each branch
    strength: float                    # summed length of attached branches


@dataclass
class FrameGraph:
    skeleton: np.ndarray
    markers: np.ndarray                # (M, 2) x, y
    area: int
    junctions: list[Junction] = field(default_factory=list)

    @property
    def centres(self) -> np.ndarray:
        return np.asarray([j.centre for j in self.junctions], np.float32).reshape(-1, 2)


def neighbour_count(skeleton: np.ndarray) -> np.ndarray:
    sk = skeleton.astype(np.uint8)
    return (cv2.filter2D(sk, -1, K3, borderType=cv2.BORDER_CONSTANT) - sk) * sk


def order_path(pixels: np.ndarray) -> list[tuple[int, int]]:
    """Order the (y, x) pixels of one skeleton branch into a walk from one end."""
    remaining = {(int(y), int(x)) for y, x in pixels}
    if not remaining:
        return []

    def nbrs(point: tuple[int, int]) -> list[tuple[int, int]]:
        y, x = point
        return [(y + dy, x + dx) for dy, dx in NEIGHBOURS if (y + dy, x + dx) in remaining]

    start = min((p for p in remaining if len(nbrs(p)) <= 1), default=min(remaining))
    path = [start]
    remaining.discard(start)
    current = start
    while True:
        options = nbrs(current)
        if not options:
            break
        current = min(options, key=lambda p: abs(p[0] - current[0]) + abs(p[1] - current[1]))
        path.append(current)
        remaining.discard(current)
    return path


def group_pixels(labels: np.ndarray, count: int) -> list[np.ndarray]:
    """One (y, x) pixel array per label 1..count-1."""
    ys, xs = np.nonzero(labels > 0)
    flat = labels[ys, xs]
    order = np.argsort(flat, kind="stable")
    pixels = np.column_stack((ys[order], xs[order]))
    return np.split(pixels, np.searchsorted(flat[order], np.arange(2, count)))


def points_at(path_xy: np.ndarray, origin: np.ndarray, offsets: Sequence[float]) -> np.ndarray:
    """Points on a path at the given arc lengths, measured from origin through the path."""
    steps = np.r_[np.hypot(*(path_xy[0] - origin)), np.hypot(*np.diff(path_xy, axis=0).T)]
    arc = np.cumsum(steps)
    return np.asarray([path_xy[min(int(np.searchsorted(arc, o)), len(path_xy) - 1)] for o in offsets], np.float32)


def sample_markers(path_xy: np.ndarray, spacing: float) -> np.ndarray:
    if len(path_xy) == 0:
        return path_xy
    arc = np.r_[0, np.cumsum(np.hypot(*np.diff(path_xy, axis=0).T))]
    keep = np.unique(np.searchsorted(arc, np.arange(0, arc[-1] + 1e-6, spacing)))
    return path_xy[keep[keep < len(path_xy)]]


def analyse_mask(mask: np.ndarray, args: argparse.Namespace) -> FrameGraph:
    area = int(mask.sum())
    skeleton = skeletonize(mask > 0)
    if not skeleton.any():
        return FrameGraph(skeleton, np.zeros((0, 2), np.float32), area)

    nb = neighbour_count(skeleton)
    junction = skeleton & (nb >= 3)
    n_branch, labels = cv2.connectedComponents((skeleton & ~junction).astype(np.uint8), connectivity=8)
    lengths = np.bincount(labels.ravel(), minlength=n_branch)
    terminal = np.zeros(n_branch, bool)
    terminal[np.unique(labels[skeleton & (nb == 1)])] = True
    spur = terminal & (lengths < args.min_branch)
    spur[0] = False

    # Prune spurs and re-detect junctions on the pruned skeleton.
    skeleton = skeleton & ~spur[labels]
    nb = neighbour_count(skeleton)
    junction = skeleton & (nb >= 3)
    n_branch, labels = cv2.connectedComponents((skeleton & ~junction).astype(np.uint8), connectivity=8)
    lengths = np.bincount(labels.ravel(), minlength=n_branch)
    radius_map = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)

    paths: dict[int, np.ndarray] = {}
    for label, pixels in enumerate(group_pixels(labels, n_branch), start=1):
        if len(pixels):
            paths[label] = np.asarray([(x, y) for y, x in order_path(pixels)], np.float32)
    markers = [sample_markers(path, args.spacing) for path in paths.values()]

    # Junction pixel clumps closer than ~4 px are one junction.
    clumps = cv2.dilate(junction.astype(np.uint8), np.ones((5, 5), np.uint8))
    n_clump, clump_labels, stats, centroids = cv2.connectedComponentsWithStats(clumps, connectivity=8)
    junctions: list[Junction] = []
    for label in range(1, n_clump):
        x, y, w, h, _ = stats[label]
        y0, y1, x0, x1 = max(0, y - 2), y + h + 2, max(0, x - 2), x + w + 2
        ring = cv2.dilate((clump_labels[y0:y1, x0:x1] == label).astype(np.uint8), K3) > 0
        attached = [int(v) for v in np.unique(labels[y0:y1, x0:x1][ring]) if v > 0 and int(v) in paths]
        if len(attached) != BRANCHES:  # 4+ branches: usually two vessels crossing in projection
            continue
        centre = centroids[label].astype(np.float32)
        widths, samples = [], []
        for branch in attached:
            path = paths[branch]
            if np.hypot(*(path[-1] - centre)) < np.hypot(*(path[0] - centre)):
                path = path[::-1]
            pts = points_at(path, centre, args.branch_offsets)
            widths.append(float(np.mean([radius_map[int(py), int(px)] for px, py in pts])))
            samples.append(pts)
        order = np.argsort(widths)[::-1]  # parent (widest) first
        junctions.append(Junction(
            centre, np.asarray(widths, np.float32)[order], np.asarray(samples, np.float32)[order],
            float(lengths[attached].sum()),
        ))

    flat = np.concatenate(markers).reshape(-1, 2) if markers else np.zeros((0, 2), np.float32)
    return FrameGraph(skeleton, flat, area, junctions)


# --------------------------------------------------------------------------- flow

def load_raft(checkpoint: Path, device: torch.device) -> tuple[Any, Any]:
    RAFT, InputPadder = base.import_raft(base.RAFT_ROOT)
    model = RAFT(base.AttrDict(small="small" in checkpoint.name, mixed_precision=False, alternate_corr=False, dropout=0.0))
    state = torch.load(str(checkpoint), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    return model.to(device).eval(), InputPadder


def to_tensor(frame: np.ndarray, scale: float) -> torch.Tensor:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if scale != 1.0:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return torch.from_numpy(rgb).permute(2, 0, 1).float()


def angiogram_box(frames: Sequence[np.ndarray]) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the image area inside the screen recording (black margins excluded).

    RAFT must run on this crop: on the full 1920x1080 recording the textureless black
    margins make it return flows of hundreds of pixels that increase the warp error.
    """
    height, width = frames[0].shape[:2]
    picks = np.linspace(0, len(frames) - 1, min(len(frames), 15)).astype(int)
    median = np.median([cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY) for i in picks], axis=0)
    content = cv2.morphologyEx((median > 12).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(content, connectivity=8)
    if n <= 1:
        return 0, 0, width, height
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, _ = (int(v) for v in stats[label])
    if w * h < 0.05 * width * height:
        return 0, 0, width, height
    return max(0, x - 4), max(0, y - 4), min(width, x + w + 4), min(height, y + h + 4)


def iter_flows(
    model: Any, InputPadder: Any, frames: Sequence[np.ndarray], pairs: Sequence[tuple[int, int]],
    box: tuple[int, int, int, int], device: torch.device, args: argparse.Namespace, logger: logging.Logger,
) -> Iterator[tuple[tuple[int, int], np.ndarray]]:
    """Yield ((source, target), full-frame flow) in order, computed on the angiogram crop."""
    height, width = frames[0].shape[:2]
    x0, y0, x1, y1 = box
    with torch.no_grad():
        for start in range(0, len(pairs), args.raft_batch_size):
            batch = pairs[start:start + args.raft_batch_size]
            a = torch.stack([to_tensor(frames[i][y0:y1, x0:x1], args.flow_scale) for i, _ in batch]).to(device)
            b = torch.stack([to_tensor(frames[j][y0:y1, x0:x1], args.flow_scale) for _, j in batch]).to(device)
            padder = InputPadder(a.shape)
            a, b = padder.pad(a, b)
            _, flow = model(a, b, iters=args.raft_iterations, test_mode=True)
            flow = padder.unpad(flow).permute(0, 2, 3, 1).cpu().numpy()
            for pair, f in zip(batch, flow):
                if args.flow_scale != 1.0:
                    f = cv2.resize(f, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) / args.flow_scale
                full = np.zeros((height, width, 2), np.float32)
                full[y0:y1, x0:x1] = f
                yield pair, full
            if (start // args.raft_batch_size) % 25 == 0:
                logger.info("RAFT: %d/%d frame pairs", min(start + len(batch), len(pairs)), len(pairs))


def sample_flow(flow: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Bilinear flow lookup at (..., 2) x, y points."""
    shape = points.shape
    pts = points.reshape(-1, 2)
    h, w = flow.shape[:2]
    x = np.clip(pts[:, 0], 0, w - 1.001)
    y = np.clip(pts[:, 1], 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    out = (
        flow[y0, x0] * (1 - fx) * (1 - fy) + flow[y0, x0 + 1] * fx * (1 - fy)
        + flow[y0 + 1, x0] * (1 - fx) * fy + flow[y0 + 1, x0 + 1] * fx * fy
    )
    return out.reshape(shape)


# ----------------------------------------------------------------------- tracking

def select_candidates(graph: FrameGraph, limit: int, separation: float) -> list[Junction]:
    chosen: list[Junction] = []
    for junction in sorted(graph.junctions, key=lambda j: -j.strength):
        if all(np.hypot(*(junction.centre - other.centre)) >= separation for other in chosen):
            chosen.append(junction)
        if len(chosen) == limit:
            break
    return chosen


class CenterlineSnapper:
    """Nearest skeleton pixel lookup for one frame."""

    def __init__(self, skeleton: np.ndarray):
        source = (~skeleton).astype(np.uint8)  # zeros = skeleton pixels
        self.distance, labels = cv2.distanceTransformWithLabels(source, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        coords = np.argwhere(source == 0)[:, ::-1].astype(np.float32)  # x, y in label order (raster scan)
        self.coords = np.vstack([np.full((1, 2), np.nan, np.float32), coords])
        self.labels = labels
        self.empty = len(coords) == 0

    def __call__(self, points: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
        flat = points.reshape(-1, 2)
        if self.empty:
            return points.copy(), np.zeros(flat.shape[0], bool).reshape(points.shape[:-1])
        h, w = self.labels.shape
        ix = np.clip(np.rint(flat[:, 0]).astype(int), 0, w - 1)
        iy = np.clip(np.rint(flat[:, 1]).astype(int), 0, h - 1)
        ok = self.distance[iy, ix] <= radius
        out = flat.copy()
        out[ok] = self.coords[self.labels[iy[ok], ix[ok]]]
        return out.reshape(points.shape), ok.reshape(points.shape[:-1])


def snap_frame(
    predicted: np.ndarray, predicted_samples: np.ndarray, graph: FrameGraph, args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centres, samples = predicted.copy(), predicted_samples.copy()
    state = np.zeros(len(predicted), np.int8)
    detections = graph.centres
    if len(detections) and len(predicted):
        dist = np.linalg.norm(predicted[:, None] - detections[None], axis=2)
        cost = np.where(dist <= args.junction_snap, dist, 1e6)
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] < 1e6:
                centres[i], state[i] = detections[j], 2
    snapper = CenterlineSnapper(graph.skeleton)
    rest = state == 0
    if rest.any():
        moved, ok = snapper(centres[rest], args.centerline_snap)
        centres[rest] = moved
        state[np.flatnonzero(rest)[ok]] = 1
    samples, _ = snapper(samples, args.centerline_snap)
    return centres, samples, state


def track(
    start: int, reference: int, candidates: Sequence[Junction], graphs: Sequence[FrameGraph],
    flow_source: Callable[[list[tuple[int, int]]], Iterator[tuple[tuple[int, int], np.ndarray]]],
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """centres (N, C, 2), branch samples (N, C, 3, K, 2), state (N, C) for frames start..N-1."""
    count, n, k = len(graphs), len(candidates), len(args.branch_offsets)
    centres = np.full((count, n, 2), np.nan, np.float32)
    samples = np.full((count, n, BRANCHES, k, 2), np.nan, np.float32)
    state = np.zeros((count, n), np.int8)
    ref_c = np.asarray([c.centre for c in candidates], np.float32)
    ref_s = np.asarray([c.samples for c in candidates], np.float32)
    centres[reference], samples[reference], state[reference] = ref_c, ref_s, 2

    for step, stop in ((1, count - 1), (-1, start)):
        pairs = [(i, i + step) for i in range(reference, stop, step)]
        cur_c, cur_s = ref_c.copy(), ref_s.copy()
        for (_, target), flow in flow_source(pairs):
            cur_c, cur_s, state[target] = snap_frame(
                cur_c + sample_flow(flow, cur_c), cur_s + sample_flow(flow, cur_s), graphs[target], args)
            centres[target], samples[target] = cur_c, cur_s
    return centres, samples, state


# ------------------------------------------------------------------------ density

def optical_density(gray: np.ndarray, kernel: int) -> np.ndarray:
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, element).astype(np.float32)
    return np.maximum(np.log((background + 1.0) / (gray.astype(np.float32) + 1.0)), 0.0)


def disk_means(image: np.ndarray, points: np.ndarray, radius: int) -> np.ndarray:
    """Mean of image inside a disk around each (x, y) point."""
    offsets = np.argwhere(np.hypot(*np.mgrid[-radius:radius + 1, -radius:radius + 1]) <= radius) - radius
    pts = np.rint(points.reshape(-1, 2)).astype(int)
    ys = np.clip(pts[:, None, 1] + offsets[None, :, 0], 0, image.shape[0] - 1)
    xs = np.clip(pts[:, None, 0] + offsets[None, :, 1], 0, image.shape[1] - 1)
    return image[ys, xs].mean(axis=1).reshape(points.shape[:-1])


# --------------------------------------------------------------------------- main

def load_masks(directory: Path, count: int, shape: tuple[int, int]) -> list[np.ndarray]:
    masks = []
    for index in range(count):
        mask = cv2.imread(str(directory / f"{index:06d}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != shape:
            raise RuntimeError(f"Missing or wrong-size mask {directory / f'{index:06d}.png'}")
        masks.append(mask > 0)
    return masks


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    logger = base.configure_logging(output)
    started = time.perf_counter()
    try:
        device_name = base.choose_device(args.device)
        frames, fps = base.decode_frames(input_path, logger)
        count, shape = len(frames), frames[0].shape[:2]

        if args.masks_dir:
            raw = load_masks(Path(args.masks_dir), count, shape)
            logger.info("Loaded %d masks from %s", count, args.masks_dir)
        else:
            raw_dir = output / "nnunet_masks"
            raw_dir.mkdir(parents=True, exist_ok=True)
            model = base.discover_model(base.NNUNET_RESULTS)
            raw, _ = base.run_nnunet(frames, raw_dir, output, model, device_name, args, logger)

        clean_dir = output / "masks"
        clean_dir.mkdir(exist_ok=True)
        graphs = []
        for index, mask in enumerate(raw):
            clean = base.fill_small_holes(base.remove_tiny_components(mask, args.min_component_area), args.max_hole_area)
            base.save_png(clean_dir / f"{index:06d}.png", clean.astype(np.uint8) * 255)
            graphs.append(analyse_mask(clean, args))
        del raw

        reference = args.reference_frame
        if reference is None:
            reference = int(np.argmax([g.area for g in graphs]))
        if not 0 <= reference < count:
            raise ValueError(f"Reference frame {reference} outside 0..{count - 1}")
        start = max(0, reference - args.frames_before)
        candidates = select_candidates(graphs[reference], args.max_candidates, args.min_separation)
        if not candidates:
            raise RuntimeError(f"No bifurcation on reference frame {reference}")
        logger.info("t = %d (vessel area %d px), tracking frames %d..%d, %d candidate bifurcations",
                    reference, graphs[reference].area, start, count - 1, len(candidates))

        box = angiogram_box(frames)
        logger.info("Angiogram crop for RAFT: x %d..%d, y %d..%d", box[0], box[2], box[1], box[3])
        device = torch.device(device_name)
        raft, padder = load_raft(base.resolve_raft_checkpoint(args.raft_checkpoint), device)
        centres, samples, state = track(
            start, reference, candidates, graphs,
            lambda pairs: iter_flows(raft, padder, frames, pairs, box, device, args, logger),
            args,
        )
        del raft
        if device_name == "cuda":
            torch.cuda.empty_cache()

        span = range(start, count)
        n = len(candidates)
        density = np.zeros((count, n, 1 + BRANCHES), np.float32)  # junction, parent, daughter 1, daughter 2
        sum_density = np.zeros((count, n), np.float64)
        roi_pixels = int((np.hypot(*np.mgrid[-args.roi_radius:args.roi_radius + 1, -args.roi_radius:args.roi_radius + 1]) <= args.roi_radius).sum())
        for index in span:
            gray = cv2.cvtColor(frames[index], cv2.COLOR_BGR2GRAY)
            sum_density[index] = disk_means(255.0 - gray.astype(np.float32), centres[index], args.roi_radius) * roi_pixels
            od = optical_density(gray, args.background_kernel)
            density[index, :, 0] = disk_means(od, centres[index], args.junction_radius)
            density[index, :, 1:] = disk_means(od, samples[index], args.sample_radius).mean(axis=2)

        s = slice(start, count)
        branch_mid = samples[s].mean(axis=3)  # (L, C, 3, 2)
        tracked = state[s] > 0
        tracks = {
            "version": 2,
            "input": str(input_path),
            "frames": count,
            "fps": fps,
            "width": shape[1],
            "height": shape[0],
            "reference": reference,
            "start": start,
            "crop": list(box),
            "reference_area": graphs[reference].area,
            "vessel_area": [g.area for g in graphs[s]],
            "spacing": args.spacing,
            "density_unit": "sum_density = sum of (255 - I) in a disk of roi_radius px; density rows = OD ln(I_background / I)",
            "state_codes": {"2": "snapped to a detected bifurcation", "1": "snapped to the centerline", "0": "flow-interpolated"},
            "candidates": [
                {
                    "id": k + 1,
                    "ref_xy": [round(float(v), 1) for v in candidates[k].centre],
                    "widths": [round(float(v), 2) for v in candidates[k].widths],
                    "strength": round(candidates[k].strength, 1),
                    "tracked_fraction": round(float(tracked[:, k].mean()), 3),
                    "x": np.round(centres[s, k, 0], 1).tolist(),
                    "y": np.round(centres[s, k, 1], 1).tolist(),
                    "state": "".join(str(int(v)) for v in state[s, k]),
                    "branch_xy": np.round(branch_mid[:, k], 1).transpose(1, 0, 2).tolist(),
                    "sum_density": np.rint(sum_density[s, k]).astype(int).tolist(),
                    "density": np.round(density[s, k].T, 4).tolist(),
                }
                for k in range(n)
            ],
            "markers": [np.rint(g.markers).astype(int).ravel().tolist() for g in graphs[s]],
            "parameters": {key: getattr(args, key) for key in (
                "frames_before", "spacing", "branch_markers", "min_branch", "junction_snap", "centerline_snap",
                "roi_radius", "junction_radius", "sample_radius", "background_kernel", "flow_scale")},
        }
        (output / "tracks.json").write_text(json.dumps(tracks, separators=(",", ":")))

        summary = {
            "status": "success",
            "input": str(input_path),
            "frames": count,
            "reference_frame": reference,
            "start_frame": start,
            "candidates": n,
            "tracked_fraction_median": round(float(np.median(tracked.mean(axis=0))), 3),
            "on_junction_fraction_median": round(float(np.median((state[s] == 2).mean(axis=0))), 3),
            "runtime_seconds": round(time.perf_counter() - started, 1),
        }
        base.write_json(output / "summary.json", summary)
        logger.info("SUCCESS | t=%d start=%d | candidates=%d | median on-vessel=%.0f%%, on-junction=%.0f%% | %.1fs",
                    reference, start, n, 100 * summary["tracked_fraction_median"],
                    100 * summary["on_junction_fraction_median"], summary["runtime_seconds"])
        return 0
    except Exception as exc:
        base.write_json(output / "summary.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        logger.exception("Tracking failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
