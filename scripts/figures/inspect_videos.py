#!/usr/bin/env python3
"""Report video properties, write anonymized contact sheets and list candidate frames per phase.

Phase candidates are screening aids computed from one uncalibrated signal. Final frames are chosen
by eye and set in figure_config.json.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

import common as c


def replay_lag(frames: np.ndarray, minimum: int = 45) -> int | None:
    """Smallest lag at which the recording repeats itself (viewers loop the cine), if any."""
    small = np.stack([cv2.resize(f, (64, 64), interpolation=cv2.INTER_AREA) for f in frames]).astype(np.float32)
    count = len(small)
    if count < 2 * minimum:
        return None
    lags = np.arange(minimum, count - 20)
    error = np.array([np.abs(small[lag:] - small[:-lag]).mean() for lag in lags])
    best = int(np.argmin(error))
    return int(lags[best]) if error[best] < 0.5 * np.median(error) else None


def phase_candidates(signal: np.ndarray, distinct: list[int]) -> dict:
    """Label distinct frames from the normalized signal around its first-pass maximum."""
    low, high = np.percentile(signal, 5), np.percentile(signal, 98)
    norm = np.clip((signal - low) / max(high - low, 1e-6), 0, 1.2)
    plateau = np.flatnonzero(norm >= 0.85)
    start, end = int(plateau[0]), int(plateau[-1])
    pick = lambda test: [i for i in distinct if i < len(norm) and test(i, norm[i])]
    return {
        "inflow": pick(lambda i, v: i < start and 0.15 <= v < 0.85),
        "full_opacification": pick(lambda i, v: start <= i <= end and v >= 0.85),
        "washout": pick(lambda i, v: i > end and 0.2 <= v < 0.85),
        "dissipation": pick(lambda i, v: i > end and v < 0.2),
    }


def contact_sheet(frames, fps, case, opts):
    count, columns, width = opts["contact_sheet_frames"], opts["contact_sheet_columns"], opts["thumbnail_px"]
    tiles = []
    for index in np.linspace(0, len(frames) - 1, count).astype(int):
        height = round(width * frames.shape[1] / frames.shape[2])
        tile = cv2.resize(frames[index], (width, height), interpolation=cv2.INTER_AREA)
        bar = np.full((24, width), 255, np.uint8)
        cv2.putText(bar, f"frame {index}  t={index / fps:.2f} s", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, 0, 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(np.vstack([bar, tile]), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255))
    while len(tiles) % columns:
        tiles.append(np.full_like(tiles[0], 255))
    body = np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])
    title = np.full((34, body.shape[1]), 255, np.uint8)
    cv2.putText(title, case, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 0, 2, cv2.LINE_AA)
    return np.vstack([title, body])


def main() -> None:
    cfg = c.load_config(__doc__)
    opts, folder, report = cfg["inspection"], c.out_dir(cfg, "video_contact_sheets"), {}
    for case in cfg["cases"]:
        frames, fps, (width, height) = c.load_video(cfg, case)
        distinct = c.distinct_frames(frames, opts["duplicate_threshold"])
        lag = replay_lag(frames)
        fx0, fy0, fx1, fy1 = opts["central_roi_fraction"]
        half = np.stack([cv2.resize(f, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for f in frames])
        h, w = half.shape[1:]
        signal = c.roi_signal(half, [int(fx0 * w), int(fy0 * h), int(fx1 * w), int(fy1 * h)],
                              cfg["sequence"]["blackhat_kernel_px"] // 2 + 1)
        first_pass = signal[:lag] if lag else signal
        candidates = {
            phase: [{"frame": i, "time_s": round(i / fps, 3), "signal": round(float(signal[i]), 3)} for i in items]
            for phase, items in phase_candidates(first_pass, distinct).items()
        }
        cv2.imwrite(str(folder / f"{case}_contact_sheet.png"), contact_sheet(frames, fps, case, opts))
        report[case] = {
            "resolution": [width, height], "fps": fps, "frame_count": len(frames),
            "duration_s": round(len(frames) / fps, 3), "distinct_image_count": len(distinct),
            "replay_lag_frames": lag, "candidate_frames_first_pass": candidates,
        }
        sizes = {k: len(v) for k, v in candidates.items()}
        print(f"{case}: {width}x{height} {fps:g} fps {len(frames)} frames {len(frames) / fps:.2f} s | "
              f"distinct {len(distinct)} | replay lag {lag} | candidates {sizes}")
    report["_note"] = ("Times are screen-recording times, not acquisition times. The signal is the mean black-hat "
                       "response in a central ROI and is unreliable when the table pans (CASE-01, CASE-02).")
    (folder / "video_inspection.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
