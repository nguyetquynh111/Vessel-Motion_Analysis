#!/usr/bin/env python3
"""Build the static review platform from track_bifurcations.py outputs.

For each <outputs>/<video>/ holding tracks.json + masks/:
  * crops the angiogram out of the screen-recording frame,
  * writes one JPEG (original) and one RGBA PNG (mask as alpha) per frame,
  * rescales every coordinate (markers, candidates, branch points) to the thumbnails,
  * writes <platform>/data/<video_id>.js and an index data.js.

Open <platform>/index.html directly (file:// works) or serve it:
  python -m http.server -d platform 8000
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "platform_template" / "index.html"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs", help="Root with one directory per video")
    parser.add_argument("--platform", type=Path, default=ROOT / "platform")
    parser.add_argument("--thumb-height", type=int, default=480)
    parser.add_argument("--title", default="Coronary bifurcation density review")
    return parser.parse_args()


def angiogram_box(path: Path, height: int, width: int) -> tuple[int, int, int, int]:
    """Bounding box (x0, y0, x1, y1) of the bright, non-black image area in the recording."""
    capture = cv2.VideoCapture(str(path))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    grays = []
    for index in np.linspace(0, count - 1, min(count, 15)).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if ok:
            grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    capture.release()
    if not grays:
        return 0, 0, width, height
    content = (np.median(grays, axis=0) > 12).astype(np.uint8)
    content = cv2.morphologyEx(content, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(content, connectivity=8)
    if n <= 1:
        return 0, 0, width, height
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, _ = stats[label]
    if w * h < 0.05 * width * height:
        return 0, 0, width, height
    pad = 4
    return max(0, x - pad), max(0, y - pad), min(width, x + w + pad), min(height, y + h + pad)


def process_video(video_dir: Path, number: int, platform: Path, args: argparse.Namespace) -> dict[str, Any]:
    tracks = json.loads((video_dir / "tracks.json").read_text())
    source = Path(tracks["input"])
    width, height, count = tracks["width"], tracks["height"], tracks["frames"]
    x0, y0, x1, y1 = tracks.get("crop") or angiogram_box(source, height, width)
    scale = min(1.0, args.thumb_height / (y1 - y0))
    tw, th = round((x1 - x0) * scale), round((y1 - y0) * scale)

    def tx(values: Any, axis: int) -> Any:
        offset = x0 if axis == 0 else y0
        array = np.asarray([np.nan if v is None else v for v in np.ravel(values)], np.float32).reshape(np.shape(values))
        return np.round((array - offset) * scale, 1)

    def json_list(array: np.ndarray) -> list:
        """NaN (frames where the bifurcation is not tracked) -> null."""
        return [None if not np.isfinite(v) else float(v) for v in array]

    slug = f"video_{number}"
    asset_dir = platform / "assets" / slug
    asset_dir.mkdir(parents=True, exist_ok=True)
    start = int(tracks["start"])
    end = int(tracks.get("end", count))
    capture = cv2.VideoCapture(str(source))
    for index in range(count):
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"{source.name}: could not decode frame {index}")
        if index >= end:
            break
        if index < start:
            continue
        crop = cv2.resize(frame[y0:y1, x0:x1], (tw, th), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(asset_dir / f"{index:06d}_o.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 82])
        mask = cv2.imread(str(video_dir / "masks" / f"{index:06d}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"{video_dir.name}: missing mask {index}")
        alpha = cv2.resize(mask[y0:y1, x0:x1], (tw, th), interpolation=cv2.INTER_AREA)
        rgba = np.dstack([np.full_like(alpha, 255)] * 3 + [alpha])
        cv2.imwrite(str(asset_dir / f"{index:06d}_m.png"), rgba, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    capture.release()

    markers = []
    for flat in tracks["markers"]:
        pts = np.asarray(flat, np.float32).reshape(-1, 2)
        pts = np.rint(np.column_stack((tx(pts[:, 0], 0), tx(pts[:, 1], 1)))).astype(int)
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < tw) & (pts[:, 1] >= 0) & (pts[:, 1] < th)
        markers.append(pts[inside].ravel().tolist())

    candidates = []
    for c in tracks["candidates"]:
        candidates.append({
            "id": c["id"],
            "ref": [float(tx(c["ref_xy"][0], 0)), float(tx(c["ref_xy"][1], 1))],
            "widths": c["widths"],
            "strength": c["strength"],
            "tracked_fraction": c["tracked_fraction"],
            "x": json_list(tx(c["x"], 0)),
            "y": json_list(tx(c["y"], 1)),
            "state": c["state"],
            "sum_density": c["sum_density"],
            "density": c["density"],
        })

    payload = {
        "id": slug,
        "number": number,
        "title": source.stem,
        "frames": count,
        "start": start,
        "length": end - start,
        "fps": tracks["fps"],
        "reference": tracks["reference"],
        "vessel_area": tracks["vessel_area"],
        "thumb": [tw, th],
        "scale": round(scale, 5),
        "crop": [int(x0), int(y0), int(x1), int(y1)],
        "method": tracks.get("method", "RAFT flow + skeleton snapping"),
        "state_codes": tracks.get("state_codes", {"2": "detected", "1": "snapped to the centerline", "0": "interpolated"}),
        "duplicate_of": tracks.get("duplicate_of"),
        "timestamps": tracks.get("timestamps"),
        "parameters": tracks["parameters"],
        "markers": markers,
        "candidates": candidates,
    }
    (platform / "data" / f"{slug}.js").write_text(
        "(window.VESSEL_DATA = window.VESSEL_DATA || {})[" + json.dumps(slug) + "] = "
        + json.dumps(payload, separators=(",", ":")) + ";\n"
    )
    print(f"{source.stem}: frames {start}..{end - 1}, t={tracks['reference']}, {len(candidates)} candidates, thumbnails {tw}x{th}")
    return {key: payload[key] for key in ("id", "number", "title", "frames", "start", "length", "reference")} | {
        "candidates": len(candidates)}


def main() -> int:
    args = parse_args()
    video_dirs = sorted(p for p in args.outputs.iterdir() if (p / "tracks.json").is_file())
    if not video_dirs:
        raise FileNotFoundError(f"No tracks.json under {args.outputs}")
    for sub in ("assets", "data"):
        if (args.platform / sub).exists():
            shutil.rmtree(args.platform / sub)
        (args.platform / sub).mkdir(parents=True)

    videos, skipped = [], []
    for video_dir in video_dirs:
        try:
            videos.append(process_video(video_dir, len(videos) + 1, args.platform, args))
        except Exception as exc:
            skipped.append({"directory": video_dir.name, "error": str(exc)})
            print(f"SKIPPED {video_dir.name}: {exc}")

    (args.platform / "data.js").write_text(
        "window.DASHBOARD = " + json.dumps({"title": args.title, "videos": videos, "skipped": skipped}) + ";\n")
    shutil.copyfile(TEMPLATE, args.platform / "index.html")
    print(f"Platform: {args.platform / 'index.html'} ({len(videos)} videos, {len(skipped)} skipped)")
    return 0 if videos else 1


if __name__ == "__main__":
    raise SystemExit(main())
