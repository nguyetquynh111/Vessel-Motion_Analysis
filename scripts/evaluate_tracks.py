#!/usr/bin/env python3
"""Compare bifurcation tracks (tracks.json) from different trackers on the same video.

Metrics, per output directory (needs <dir>/tracks.json and <dir>/masks/):
  on-vessel accuracy  share of tracked positions lying within --tolerance px of the
                      vessel mask of that frame (overall and per state)
  continuity          share of span frames each candidate is tracked, longest unbroken
                      run, number of breaks, share of candidates still tracked at the end
  jumps               identity-switch proxy without ground truth: a step whose
                      displacement differs from the median displacement of all tracks in
                      that step by more than --jump px (a point leaping to another vessel)
  FB agreement        (matching tracker only) forward/backward identity agreement
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("outputs", nargs="+", type=Path, help="Tracker output directories (label=path allowed)")
    parser.add_argument("--tolerance", type=float, default=3.0)
    parser.add_argument("--jump", type=float, default=20.0)
    parser.add_argument("--json", type=Path, help="Also write the metrics here")
    return parser.parse_args()


def runs(mask: np.ndarray) -> list[int]:
    out, cur = [], 0
    for v in mask:
        if v:
            cur += 1
        elif cur:
            out.append(cur)
            cur = 0
    if cur:
        out.append(cur)
    return out


def evaluate(directory: Path, tolerance: float, jump: float) -> dict:
    t = json.loads((directory / "tracks.json").read_text())
    start, cands = t["start"], t["candidates"]
    L = len(cands[0]["state"]) if cands else 0
    xs = np.array([[np.nan if v is None else v for v in c["x"]] for c in cands], np.float32)  # (C, L)
    ys = np.array([[np.nan if v is None else v for v in c["y"]] for c in cands], np.float32)
    states = np.array([[int(ch) for ch in c["state"]] for c in cands])
    # RAFT baseline: state 0 = interpolated but still has a position; matching: 0 = not tracked
    has_pos = np.isfinite(xs) & np.isfinite(ys)
    tracked = states > 0 if t.get("version", 2) >= 3 else has_pos

    on = np.zeros_like(has_pos)
    for li in range(L):
        mask = cv2.imread(str(directory / "masks" / f"{start + li:06d}.png"), cv2.IMREAD_GRAYSCALE) > 0
        dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
        ok = has_pos[:, li]
        px = np.clip(np.rint(xs[ok, li]).astype(int), 0, mask.shape[1] - 1)
        py = np.clip(np.rint(ys[ok, li]).astype(int), 0, mask.shape[0] - 1)
        on[ok, li] = dist[py, px] <= tolerance

    by_state = {}
    for code in sorted(set(states.ravel().tolist())):
        sel = has_pos & (states == code)
        if sel.any():
            by_state[str(code)] = {"positions": int(sel.sum()), "on_vessel": round(float(on[sel].mean()), 4)}

    # jumps: residual displacement vs. the median displacement of all tracks in that step
    jumps, steps = 0, 0
    jump_tracks = set()
    for li in range(1, L):
        ok = has_pos[:, li] & has_pos[:, li - 1]
        if ok.sum() < 3:
            continue
        disp = np.stack([xs[ok, li] - xs[ok, li - 1], ys[ok, li] - ys[ok, li - 1]], axis=1)
        if not np.any(np.abs(disp) > 0.5):
            continue  # duplicate frame: nothing moved
        residual = np.linalg.norm(disp - np.median(disp, axis=0), axis=1)
        steps += int(ok.sum())
        bad = residual > jump
        jumps += int(bad.sum())
        jump_tracks.update(np.flatnonzero(ok)[bad].tolist())

    tracked_frac = tracked.mean(axis=1)
    longest = np.array([max(runs(r), default=0) / L for r in tracked])
    breaks = np.array([max(0, len(runs(r)) - 1) for r in tracked])
    result = {
        "candidates": len(cands),
        "span_frames": L,
        "positions": int(has_pos.sum()),
        "on_vessel_accuracy": round(float(on[has_pos].mean()), 4) if has_pos.any() else None,
        "on_vessel_by_state": by_state,
        "on_vessel_over_span": round(float((on & tracked).sum() / max(1, tracked.size)), 4),
        "tracked_fraction_median": round(float(np.median(tracked_frac)), 4),
        "tracked_fraction_mean": round(float(tracked_frac.mean()), 4),
        "longest_run_median": round(float(np.median(longest)), 4),
        "breaks_median": float(np.median(breaks)),
        "anchored_fraction_median": round(float(np.median((states > 0).mean(axis=1))), 4),
        "tracked_at_last_frame": round(float(tracked[:, -1].mean()), 4),
        "jump_events": jumps,
        "jump_rate_per_1000_moves": round(1000 * jumps / max(steps, 1), 2),
        "tracks_with_jumps": len(jump_tracks),
    }
    if "identity_check" in t:
        ic = t["identity_check"]
        result["fb_agreement"] = round(ic["fb_agree"] / max(ic["fb_links"], 1), 4)
        result["fb_switches"] = ic["fb_switches"]
    return result


def main() -> int:
    args = parse_args()
    report = {}
    for item in args.outputs:
        report[f"{item.parent.name}/{item.name}"] = evaluate(item, args.tolerance, args.jump)
    print(json.dumps(report, indent=2))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
