#!/usr/bin/env python3
"""Bifurcation tracking by detection + matching (no optical flow).

Same inputs/outputs as track_bifurcations.py (the RAFT baseline, left unchanged),
but tracking never uses RAFT:

1) Detection: nnU-Net mask -> pruned skeleton -> bifurcations (junctions with exactly
   3 non-spur branches) in EVERY frame, each with its 3 branch directions and widths.
2) Duplicate frames (the recordings repeat ~50-60% of frames) are detected from the
   image itself. Matching runs only between distinct images; a duplicate inherits the
   result of the image it repeats, so every original frame index / timestamp is kept.
3) Matching consecutive distinct frames:
   a. confident pairs = mutual nearest neighbours within --gate px whose branch
      directions agree within --confident-angle deg;
   b. their displacements give a local motion estimate (Gaussian-weighted by
      distance, --motion-sigma px) used to predict where each track moves;
   c. Hungarian assignment on  distance/--match-radius + angle/--max-angle
      + --width-weight * |log width ratio|, gated by --match-radius and --max-angle
      so unrelated bifurcations are never linked.
4) Gaps: an unmatched track is carried by the local motion for up to --max-gap
   distinct frames. If it is re-detected, the gap is filled by linear interpolation
   (state 1). After that the track turns dormant: it keeps drifting with the local motion
   of its neighbours, and a free detection within --relink-radius px of that prediction
   with matching branch geometry, within --relink-window distinct frames, continues the
   SAME identity (the frames in between stay untracked). Otherwise the identity ends.
5) Candidates shown on the platform = tracks detected on t (largest vessel area).
   Tracking covers t-3 .. last frame. Forward and backward passes are both run;
   their agreement is reported as an identity-consistency check.

   When a track is not linked to a detection, a template (NCC) match against the
   patch around its last detection keeps it alive at the matched position if the
   score is >= --ncc-accept (the template is refreshed only on detections, so it
   does not drift; it is not trusted after --max-template-age distinct frames).

State per frame: 2 = detected, 3 = template-tracked, 1 = gap-interpolated,
0 = not tracked (before birth / after the track ended).
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import track_bifurcations as tb  # skeleton analysis, density, crop helpers; RAFT is never loaded

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

base = tb.base
PERMUTATIONS = np.array(list(itertools.permutations(range(3))))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--masks-dir", help="Reuse per-frame masks (000000.png ...) instead of running nnU-Net")
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None, help="nnU-Net device")
    parser.add_argument("--reference-frame", type=int)
    parser.add_argument("--frames-before", type=int, default=5, help="Span starts at t - this")
    parser.add_argument("--frames-after", type=int, default=25, help="Span ends at t + this (negative: to the last frame)")
    parser.add_argument("--spacing", type=float, default=5.0)
    parser.add_argument("--branch-markers", default="2,3,4")
    parser.add_argument("--min-branch", type=int, default=15)
    parser.add_argument("--min-component-area", type=int, default=64)
    parser.add_argument("--max-hole-area", type=int, default=64)
    parser.add_argument("--duplicate-threshold", type=float, default=1.5,
                        help="Mean abs grey difference below which a frame repeats the previous one")
    parser.add_argument("--gate", type=float, default=60.0, help="Search radius for confident pairs (px)")
    parser.add_argument("--confident-angle", type=float, default=20.0)
    parser.add_argument("--motion-sigma", type=float, default=120.0)
    parser.add_argument("--match-radius", type=float, default=25.0, help="Max distance prediction -> detection (px)")
    parser.add_argument("--max-angle", type=float, default=45.0, help="Max mean branch-angle difference (deg)")
    parser.add_argument("--width-weight", type=float, default=0.5)
    parser.add_argument("--max-gap", type=int, default=10,
                        help="Distinct frames a track may go without a detection or a confident template match")
    parser.add_argument("--no-ncc", action="store_true", help="Disable template (NCC) prediction")
    parser.add_argument("--ncc-half", type=int, default=20, help="Template half-size (px); template is 2*half+1")
    parser.add_argument("--ncc-search", type=int, default=20, help="Search radius around the motion prediction (px)")
    parser.add_argument("--ncc-min", type=float, default=0.7, help="NCC score to use the match as the prediction")
    parser.add_argument("--ncc-accept", type=float, default=0.8,
                        help="NCC score to keep a track alive at the match position when no detection is linked")
    parser.add_argument("--max-template-age", type=int, default=15,
                        help="Distinct frames after the last detection beyond which the template is not trusted")
    parser.add_argument("--relink-window", type=int, default=60,
                        help="Distinct frames an ended track waits to be re-linked to the same identity (0 = off)")
    parser.add_argument("--relink-radius", type=float, default=50.0,
                        help="Max distance between a dormant track's motion prediction and a new detection (px)")
    parser.add_argument("--roi-radius", type=int, default=10)
    parser.add_argument("--junction-radius", type=int, default=6)
    parser.add_argument("--sample-radius", type=int, default=3)
    parser.add_argument("--background-kernel", type=int, default=31)
    parser.add_argument("--disable-tta", action="store_true")
    parser.add_argument("--reuse-cache", action="store_true")
    parser.add_argument("--keep-intermediate", action="store_true")
    args = parser.parse_args()
    args.branch_offsets = [int(v) * args.spacing for v in args.branch_markers.split(",")]
    return args


# --------------------------------------------------------------------- detections

@dataclass
class Detections:
    centres: np.ndarray     # (n, 2)
    dirs: np.ndarray        # (n, 3, 2) unit vectors, parent (widest) first
    widths: np.ndarray      # (n, 3)
    samples: np.ndarray     # (n, 3, K, 2)
    strength: np.ndarray    # (n,)


def detections_of(graph: tb.FrameGraph, k: int) -> Detections:
    if not graph.junctions:
        return Detections(np.zeros((0, 2), np.float32), np.zeros((0, 3, 2), np.float32),
                          np.zeros((0, 3), np.float32), np.zeros((0, 3, k, 2), np.float32), np.zeros(0, np.float32))
    centres = np.asarray([j.centre for j in graph.junctions], np.float32)
    samples = np.asarray([j.samples for j in graph.junctions], np.float32)
    vectors = samples[:, :, -1, :] - centres[:, None, :]
    dirs = vectors / np.maximum(np.linalg.norm(vectors, axis=2, keepdims=True), 1e-6)
    return Detections(centres, dirs, np.asarray([j.widths for j in graph.junctions], np.float32),
                      samples, np.asarray([j.strength for j in graph.junctions], np.float32))


def angle_matrix(dirs_a: np.ndarray, dirs_b: np.ndarray) -> np.ndarray:
    """Mean branch-angle difference (deg) for every pair, minimised over branch permutations."""
    if len(dirs_a) == 0 or len(dirs_b) == 0:
        return np.zeros((len(dirs_a), len(dirs_b)), np.float32)
    cos = np.einsum("aid,bjd->abij", dirs_a, dirs_b)                    # (a, b, 3, 3)
    ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    per_perm = ang[:, :, np.arange(3)[None, :], PERMUTATIONS].mean(axis=3)  # (a, b, 6)
    return per_perm.min(axis=2)


def width_matrix(wa: np.ndarray, wb: np.ndarray) -> np.ndarray:
    a = np.sort(np.maximum(wa, 0.5), axis=1)
    b = np.sort(np.maximum(wb, 0.5), axis=1)
    return np.abs(np.log(a[:, None, :] / b[None, :, :])).mean(axis=2)


# ------------------------------------------------------------------------ tracking

@dataclass
class Track:
    id: int
    pos: np.ndarray                       # current (possibly predicted) position
    dirs: np.ndarray
    widths: np.ndarray
    last_seen: int                        # distinct-frame index of the last detection
    template: Optional[np.ndarray] = None  # grey patch around the last detection
    lost: int = 0
    alive: bool = True
    dormant: bool = False                 # ended, but may still be re-linked to a new detection
    relinks: int = 0
    det: dict[int, int] = field(default_factory=dict)          # distinct-frame index -> detection index
    ncc: dict[int, np.ndarray] = field(default_factory=dict)     # distinct-frame index -> template-tracked xy
    filled: dict[int, np.ndarray] = field(default_factory=dict)  # distinct-frame index -> interpolated xy


def cut_template(gray: np.ndarray, centre: np.ndarray, half: int) -> Optional[np.ndarray]:
    x, y = int(round(centre[0])), int(round(centre[1]))
    if x - half < 0 or y - half < 0 or x + half >= gray.shape[1] or y + half >= gray.shape[0]:
        return None
    patch = gray[y - half:y + half + 1, x - half:x + half + 1]
    return patch if patch.std() > 1.0 else None


def ncc_locate(gray: np.ndarray, template: np.ndarray, around: np.ndarray, search: int) -> tuple[Optional[np.ndarray], float]:
    """Best template position (x, y) within +-search px of `around`, and its NCC score."""
    half = template.shape[0] // 2
    x, y = int(round(around[0])), int(round(around[1]))
    x0, y0 = max(0, x - search - half), max(0, y - search - half)
    x1, y1 = min(gray.shape[1], x + search + half + 1), min(gray.shape[0], y + search + half + 1)
    region = gray[y0:y1, x0:x1]
    if region.shape[0] < template.shape[0] or region.shape[1] < template.shape[1]:
        return None, -1.0
    scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, loc = cv2.minMaxLoc(scores)
    return np.array([x0 + loc[0] + half, y0 + loc[1] + half], np.float32), float(best)


def local_motion(points: np.ndarray, origins: np.ndarray, shifts: np.ndarray, sigma: float) -> np.ndarray:
    if len(origins) == 0:
        return np.zeros_like(points)
    d2 = ((points[:, None, :] - origins[None, :, :]) ** 2).sum(axis=2)
    w = np.exp(-d2 / (2 * sigma ** 2)) + 1e-12
    return (w[:, :, None] * shifts[None, :, :]).sum(axis=1) / w.sum(axis=1, keepdims=True)


def refine_with_templates(
    active: Sequence[Track], predicted: np.ndarray, grays: dict[int, np.ndarray], frame: int, step: int,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace motion predictions by template-match positions where the match is confident."""
    out = predicted.copy()
    scores = np.full(len(active), -1.0)
    gray = grays[frame]
    for i, t in enumerate(active):
        if t.template is None or step - t.last_seen > args.max_template_age:
            continue
        where, score = ncc_locate(gray, t.template, predicted[i], args.ncc_search)
        scores[i] = score
        if where is not None and score >= args.ncc_min:
            out[i] = where
    return out, scores


def run_tracker(
    order: Sequence[int], dets: dict[int, Detections], args: argparse.Namespace,
    grays: Optional[dict[int, np.ndarray]] = None,
) -> list[Track]:
    """Track over distinct frames in the given order (forward or reversed)."""
    tracks: list[Track] = []
    next_id = 1
    use_ncc = grays is not None and not args.no_ncc

    def spawn(step: int, indices) -> None:
        nonlocal next_id
        d = dets[order[step]]
        for j in indices:
            template = cut_template(grays[order[step]], d.centres[j], args.ncc_half) if use_ncc else None
            tracks.append(Track(next_id, d.centres[j].copy(), d.dirs[j], d.widths[j], step, template, det={step: j}))
            next_id += 1

    spawn(0, range(len(dets[order[0]].centres)))
    for step in range(1, len(order)):
        d = dets[order[step]]
        active = [t for t in tracks if t.alive and not t.dormant]
        dormant = [t for t in tracks if t.alive and t.dormant]
        if not active and not dormant:
            spawn(step, range(len(d.centres)))
            continue
        origins = np.zeros((0, 2), np.float32)
        shifts = np.zeros((0, 2), np.float32)
        pos = np.asarray([t.pos for t in active], np.float32).reshape(-1, 2)
        tdirs = np.asarray([t.dirs for t in active], np.float32).reshape(-1, 3, 2)
        twid = np.asarray([t.widths for t in active], np.float32).reshape(-1, 3)

        if len(d.centres) and len(active):
            dist = np.linalg.norm(pos[:, None] - d.centres[None], axis=2)
            ang = angle_matrix(tdirs, d.dirs)
            # a/b) confident mutual nearest pairs -> local motion field
            nn_t, nn_d = dist.argmin(axis=1), dist.argmin(axis=0)
            pairs = [(i, j) for i, j in enumerate(nn_t)
                     if nn_d[j] == i and dist[i, j] <= args.gate and ang[i, j] <= args.confident_angle
                     and active[i].lost == 0]
            origins = np.asarray([pos[i] for i, _ in pairs], np.float32).reshape(-1, 2)
            shifts = np.asarray([d.centres[j] - pos[i] for i, j in pairs], np.float32).reshape(-1, 2)
            predicted = pos + local_motion(pos, origins, shifts, args.motion_sigma)
            predicted, ncc_score = refine_with_templates(active, predicted, grays, order[step], step, args) \
                if use_ncc else (predicted, np.full(len(active), -1.0))
            # c) gated Hungarian on distance + branch geometry
            pdist = np.linalg.norm(predicted[:, None] - d.centres[None], axis=2)
            cost = pdist / args.match_radius + ang / args.max_angle + args.width_weight * width_matrix(twid, d.widths)
            cost[(pdist > args.match_radius) | (ang > args.max_angle)] = 1e6
            rows, cols = linear_sum_assignment(cost)
            matched = {i: j for i, j in zip(rows, cols) if cost[i, j] < 1e6}
        else:
            pos_pred = pos + 0.0
            predicted, ncc_score = refine_with_templates(active, pos_pred, grays, order[step], step, args) \
                if use_ncc else (pos_pred, np.full(len(active), -1.0))
            matched = {}

        used = set(matched.values())
        for i, t in enumerate(active):
            if i in matched:
                j = matched[i]
                # fill frames that had neither a detection nor a template match, between two known positions
                known = sorted([s for s in t.det if s < step] + [s for s in t.ncc if s < step])
                a = known[-1] if known else t.last_seen
                if a < step - 1:
                    pa = t.ncc[a] if a in t.ncc else dets[order[a]].centres[t.det[a]]
                    for g in range(a + 1, step):
                        t.filled[g] = pa + (d.centres[j] - pa) * (g - a) / (step - a)
                t.pos, t.dirs, t.widths = d.centres[j].copy(), d.dirs[j], d.widths[j]
                t.det[step], t.last_seen, t.lost = j, step, 0
                if use_ncc:
                    fresh = cut_template(grays[order[step]], d.centres[j], args.ncc_half)
                    t.template = fresh if fresh is not None else t.template
            elif ncc_score[i] >= args.ncc_accept and step - t.last_seen <= args.max_template_age:
                t.pos = predicted[i]
                t.ncc[step] = predicted[i].copy()
                t.lost = 0
            else:
                t.pos = predicted[i]
                t.lost += 1
                if t.lost > args.max_gap or step - t.last_seen > args.max_gap + args.max_template_age:
                    if args.relink_window > 0:
                        t.dormant = True
                    else:
                        t.alive = False

        # Re-link: a dormant track drifts with the local motion of its neighbours; a free detection at its
        # predicted place with matching branch geometry continues the SAME identity (the gap stays untracked).
        if dormant and len(d.centres):
            dpos = np.asarray([t.pos for t in dormant], np.float32)
            dpos = dpos + local_motion(dpos, origins, shifts, args.motion_sigma)
            free = [j for j in range(len(d.centres)) if j not in used]
            if free:
                dist = np.linalg.norm(dpos[:, None] - d.centres[free][None], axis=2)
                ang = angle_matrix(np.asarray([t.dirs for t in dormant], np.float32), d.dirs[free])
                wid = width_matrix(np.asarray([t.widths for t in dormant], np.float32), d.widths[free])
                cost = dist / args.relink_radius + ang / args.max_angle + args.width_weight * wid
                cost[(dist > args.relink_radius) | (ang > args.max_angle)] = 1e6
                for r, c in zip(*linear_sum_assignment(cost)):
                    if cost[r, c] >= 1e6:
                        continue
                    t, j = dormant[r], free[c]
                    t.pos, t.dirs, t.widths = d.centres[j].copy(), d.dirs[j], d.widths[j]
                    t.det[step], t.last_seen, t.lost, t.dormant = j, step, 0, False
                    t.relinks += 1
                    if use_ncc:
                        fresh = cut_template(grays[order[step]], d.centres[j], args.ncc_half)
                        t.template = fresh if fresh is not None else t.template
                    used.add(j)
            for r, t in enumerate(dormant):
                if t.dormant:
                    t.pos = dpos[r]
        elif dormant:
            for t in dormant:
                t.pos = t.pos + local_motion(t.pos[None], origins, shifts, args.motion_sigma)[0]
        for t in dormant:
            if t.dormant and step - t.last_seen > args.relink_window:
                t.alive = False
        spawn(step, [j for j in range(len(d.centres)) if j not in used])
    return tracks


# -------------------------------------------------------------------------- main

def duplicate_owner(frames: Sequence[np.ndarray], box: tuple[int, int, int, int], threshold: float) -> list[int]:
    """owner[i] = index of the first frame of the run of identical images containing i."""
    x0, y0, x1, y1 = box
    owner, prev = [], None
    for i, frame in enumerate(frames):
        g = cv2.resize(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25,
                       interpolation=cv2.INTER_AREA).astype(np.float32)
        same = prev is not None and float(np.abs(g - prev).mean()) < threshold
        owner.append(owner[-1] if same else i)
        prev = g
    return owner


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    logger = base.configure_logging(output)
    started = time.perf_counter()
    try:
        frames, fps = base.decode_frames(input_path, logger)
        count, shape = len(frames), frames[0].shape[:2]
        if args.masks_dir:
            raw = tb.load_masks(Path(args.masks_dir), count, shape)
        else:
            raw_dir = output / "nnunet_masks"
            raw_dir.mkdir(parents=True, exist_ok=True)
            device = base.choose_device(args.device)
            raw, _ = base.run_nnunet(frames, raw_dir, output, base.discover_model(base.NNUNET_RESULTS), device, args, logger)

        clean_dir = output / "masks"
        clean_dir.mkdir(exist_ok=True)
        box = tb.angiogram_box(frames)
        owner = duplicate_owner(frames, box, args.duplicate_threshold)
        graphs: dict[int, tb.FrameGraph] = {}
        cleans: dict[int, np.ndarray] = {}
        areas = np.zeros(count, np.int64)
        for i, mask in enumerate(raw):
            clean = base.fill_small_holes(base.remove_tiny_components(mask, args.min_component_area), args.max_hole_area)
            base.save_png(clean_dir / f"{i:06d}.png", clean.astype(np.uint8) * 255)
            areas[i] = int(clean.sum())
            if owner[i] == i:
                cleans[i] = clean
        del raw
        for i, clean in cleans.items():
            graphs[i] = tb.analyse_mask(clean, args)
        del cleans

        reference = args.reference_frame if args.reference_frame is not None else int(np.argmax(areas))
        start = max(0, reference - args.frames_before)
        end = count if args.frames_after < 0 else min(count, reference + args.frames_after + 1)
        span = list(range(start, end))
        # The first frame of the span is always processed, even if it repeats an earlier frame.
        own = {i: (owner[i] if owner[i] >= start else start) for i in span}
        if start not in graphs:
            graphs[start] = tb.analyse_mask(cv2.imread(str(clean_dir / f"{start:06d}.png"), 0) > 0, args)
        distinct = sorted(set(own.values()))
        k = len(args.branch_offsets)
        dets = {f: detections_of(graphs[f], k) for f in distinct}
        ref_frame = own[reference]
        ref_step = distinct.index(ref_frame)
        logger.info("t=%d (area %d px), span %d..%d: %d frames, %d distinct images (%.0f%% duplicates), "
                    "median %d bifurcations per image", reference, areas[reference], start, end - 1, len(span),
                    len(distinct), 100 * (1 - len(distinct) / len(span)),
                    int(np.median([len(dets[f].centres) for f in distinct])))

        grays = {f: cv2.cvtColor(frames[f], cv2.COLOR_BGR2GRAY) for f in distinct}
        forward = run_tracker(distinct, dets, args, grays)
        backward = run_tracker(distinct[::-1], dets, args, grays)
        n_steps = len(distinct)
        # map backward step indices to forward ones
        back_by_det = {(n_steps - 1 - s, j): t.id for t in backward for s, j in t.det.items()}

        candidates = sorted((t for t in forward if ref_step in t.det),
                            key=lambda t: -float(dets[ref_frame].strength[t.det[ref_step]]))
        logger.info("%d candidate bifurcations on t", len(candidates))

        # ---- forward/backward identity consistency
        fb_agree = fb_total = fb_switches = 0
        for t in candidates:
            prev_b = None
            for s in sorted(t.det):
                b = back_by_det.get((s, t.det[s]))
                if b is None:
                    continue
                fb_total += 1
                if prev_b is not None and b != prev_b:
                    fb_switches += 1
                else:
                    fb_agree += 1
                prev_b = b

        # ---- expand to every original frame (duplicates inherit their image's result)
        step_of = {f: s for s, f in enumerate(distinct)}
        n = len(candidates)
        L = len(span)
        xy = np.full((L, n, 2), np.nan, np.float32)
        samples = np.full((L, n, 3, k, 2), np.nan, np.float32)
        state = np.zeros((L, n), np.int8)
        for c, t in enumerate(candidates):
            for li, frame in enumerate(span):
                s = step_of[own[frame]]
                if s in t.det:
                    d = dets[distinct[s]]
                    xy[li, c], samples[li, c], state[li, c] = d.centres[t.det[s]], d.samples[t.det[s]], 2
                elif s in t.ncc:
                    xy[li, c], state[li, c] = t.ncc[s], 3
                elif s in t.filled:
                    xy[li, c], state[li, c] = t.filled[s], 1

        # ---- density (sum density + OD), identical definitions to the RAFT baseline
        roi_pixels = int((np.hypot(*np.mgrid[-args.roi_radius:args.roi_radius + 1, -args.roi_radius:args.roi_radius + 1]) <= args.roi_radius).sum())
        sum_density = np.zeros((L, n), np.float64)
        od = np.zeros((L, n, 4), np.float32)
        for li, frame in enumerate(span):
            ok = state[li] > 0
            if not ok.any():
                continue
            gray = cv2.cvtColor(frames[frame], cv2.COLOR_BGR2GRAY)
            sum_density[li, ok] = tb.disk_means(255.0 - gray.astype(np.float32), xy[li, ok], args.roi_radius) * roi_pixels
            odm = tb.optical_density(gray, args.background_kernel)
            od[li, ok, 0] = tb.disk_means(odm, xy[li, ok], args.junction_radius)
            det_ok = state[li] == 2
            if det_ok.any():
                od[li, det_ok, 1:] = tb.disk_means(odm, samples[li, det_ok], args.sample_radius).mean(axis=2)

        def clean_list(a: np.ndarray, digits: int) -> list:
            return [None if not np.isfinite(v) else round(float(v), digits) for v in a]

        tracked = state > 0
        relinks = int(sum(t.relinks for t in candidates))
        tracks_json = {
            "version": 3,
            "method": "detection + Hungarian matching (no optical flow)",
            "input": str(input_path),
            "frames": count,
            "fps": fps,
            "timestamps": [round(f / fps, 4) for f in span],
            "duplicate_of": [owner[f] for f in span],
            "width": shape[1],
            "height": shape[0],
            "reference": reference,
            "start": start,
            "end": end,
            "crop": list(box),
            "vessel_area": [int(areas[f]) for f in span],
            "spacing": args.spacing,
            "state_codes": {"2": "detected", "3": "template-tracked (NCC)", "1": "gap-interpolated", "0": "not tracked"},
            "candidates": [
                {
                    "id": t.id,
                    "ref_xy": [round(float(v), 1) for v in dets[ref_frame].centres[t.det[ref_step]]],
                    "widths": [round(float(v), 2) for v in dets[ref_frame].widths[t.det[ref_step]]],
                    "strength": round(float(dets[ref_frame].strength[t.det[ref_step]]), 1),
                    "tracked_fraction": round(float(tracked[:, c].mean()), 3),
                    "x": clean_list(xy[:, c, 0], 1),
                    "y": clean_list(xy[:, c, 1], 1),
                    "state": "".join(str(int(v)) for v in state[:, c]),
                    "sum_density": [int(round(v)) for v in sum_density[:, c]],
                    "density": np.round(od[:, c].T, 4).tolist(),
                }
                for c, t in enumerate(candidates)
            ],
            "markers": [np.rint(graphs[own[f]].markers).astype(int).ravel().tolist() for f in span],
            "parameters": {key: getattr(args, key) for key in (
                "frames_before", "frames_after", "spacing", "min_branch", "duplicate_threshold", "gate", "confident_angle",
                "motion_sigma", "match_radius", "max_angle", "width_weight", "max_gap", "relink_window", "relink_radius",
                "no_ncc", "ncc_half", "ncc_search",
                "ncc_min", "ncc_accept", "max_template_age", "roi_radius")},
            "identity_check": {"fb_links": fb_total, "fb_agree": fb_agree, "fb_switches": fb_switches,
                               "relinks": relinks},
        }
        (output / "tracks.json").write_text(json.dumps(tracks_json, separators=(",", ":")))
        summary = {
            "status": "success", "frames": count, "reference_frame": reference, "start_frame": start,
            "distinct_images": len(distinct), "candidates": n,
            "tracked_fraction_median": round(float(np.median(tracked.mean(axis=0))), 3) if n else 0.0,
            "fb_agreement": round(fb_agree / max(fb_total, 1), 4), "fb_switches": fb_switches,
            "runtime_seconds": round(time.perf_counter() - started, 1),
        }
        base.write_json(output / "summary.json", summary)
        logger.info("SUCCESS | candidates=%d | median tracked %.0f%% | FB agreement %.1f%% (%d switches) | %.1fs",
                    n, 100 * summary["tracked_fraction_median"], 100 * summary["fb_agreement"], fb_switches,
                    summary["runtime_seconds"])
        return 0
    except Exception as exc:
        base.write_json(output / "summary.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        logger.exception("Tracking failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
