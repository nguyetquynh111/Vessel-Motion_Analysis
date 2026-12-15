"""Shared loading, measurement, styling and export helpers for the chapter figures."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PHASES = ("inflow", "full", "washout")
PHASE_NAMES = {"inflow": "Inflow", "full": "Full opacification", "washout": "Washout"}
EIGHT = np.ones((3, 3), int)  # 8-connectivity everywhere


# ---------------------------------------------------------------- config / IO
def load_config(description: str = "") -> dict:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=HERE / "figure_config.json")
    return json.loads(parser.parse_args().config.read_text())


def out_dir(cfg: dict, *sub: str) -> Path:
    path = ROOT.joinpath(cfg["paths"]["output_dir"], *sub)
    path.mkdir(parents=True, exist_ok=True)
    return path


def update_json(path: Path, key: str, value) -> None:
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = value
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def video_path(cfg: dict, case: str) -> Path:
    """Resolve an anonymous case ID. Filenames are never printed or exported."""
    spec = cfg["cases"][case]
    videos = sorted((ROOT / cfg["paths"]["video_dir"]).glob("*.mp4"))
    if spec["video_index"] >= len(videos):
        raise FileNotFoundError(f"{case}: no video at index {spec['video_index']}")
    path = videos[spec["video_index"]]
    if spec.get("sha256_prefix"):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not digest.startswith(spec["sha256_prefix"]):
            raise RuntimeError(f"{case}: content hash mismatch; data/ has changed, so update video_index")
    return path


def load_video(cfg: dict, case: str) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Grayscale frames cropped to image_box (which excludes viewer overlays), fps, (width, height)."""
    x0, y0, x1, y1 = cfg["cases"][case]["image_box"]
    capture = cv2.VideoCapture(str(video_path(cfg, case)))
    fps, frames, size = capture.get(cv2.CAP_PROP_FPS), [], (0, 0)
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        size = (frame.shape[1], frame.shape[0])
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1])
    capture.release()
    if not frames:
        raise RuntimeError(f"{case}: video could not be decoded")
    return np.stack(frames), fps, size


def load_prediction(cfg: dict, case: str, frame: int) -> np.ndarray:
    """Raw per-frame nnU-Net mask written by the project's inference, cropped to image_box."""
    folder = ROOT / cfg["paths"]["segmentation_root"] / video_path(cfg, case).stem / "nnunet_masks"
    mask = cv2.imread(str(folder / f"{frame:06d}.png"), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"{case}: no nnU-Net mask for frame {frame}; run slurm/infer_all.sbatch first")
    x0, y0, x1, y1 = cfg["cases"][case]["image_box"]
    return mask[y0:y1, x0:x1] > 127


def phase_of(key: str) -> str:
    """Phase of a selected-frame key; "washout_2" is a second representative frame of "washout"."""
    phase = key.split("_")[0]
    if phase not in PHASES:
        raise ValueError(f"Unknown phase in sequence.frames: {key}")
    return phase


def selected_frames(cfg: dict) -> dict[str, int]:
    """Selected frames by key, checked to be chronological and in phase order inside one injection pass."""
    seq = cfg["sequence"]
    frames = dict(sorted(seq["frames"].items(), key=lambda item: item[1]))
    order = [PHASES.index(phase_of(key)) for key in frames]
    indices = list(frames.values())
    if order != sorted(order) or len(set(indices)) != len(indices) or set(order) != set(range(len(PHASES))) \
            or indices[0] < seq["first_frame"] or indices[-1] > seq["last_frame"]:
        raise ValueError("Selected frames must cover every phase in chronological order inside one injection pass")
    return frames


# ---------------------------------------------------------------- measurements
def distinct_frames(frames: np.ndarray, threshold: float) -> list[int]:
    small = np.stack([cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA) for f in frames]).astype(np.float32)
    step = np.abs(np.diff(small, axis=0)).mean((1, 2))
    return [0] + [int(i) + 1 for i in np.flatnonzero(step > threshold)]


def blackhat(gray: np.ndarray, size: int) -> np.ndarray:
    """Dark structures narrower than `size`, in gray levels; suppresses the smooth background."""
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.5).astype(np.float32)
    return cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))


def roi_signal(frames: np.ndarray, roi: list[int], kernel: int) -> np.ndarray:
    x0, y0, x1, y1 = roi
    return np.array([blackhat(f, kernel)[y0:y1, x0:x1].mean() for f in frames])


def _enhance(gray: np.ndarray) -> np.ndarray:
    log = np.log(cv2.GaussianBlur(gray, (0, 0), 1.5).astype(np.float32) + 1)
    return np.clip(128 + 400 * (log - cv2.GaussianBlur(log, (0, 0), 25)), 0, 255).astype(np.uint8)


def flow(source: np.ndarray, target: np.ndarray, smoothing: float) -> np.ndarray:
    """Smoothed DIS optical flow on local-contrast images."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    dis.setVariationalRefinementAlpha(40)
    return cv2.GaussianBlur(dis.calc(_enhance(source), _enhance(target), None), (0, 0), smoothing)


def reference_lumen(cfg: dict) -> np.ndarray:
    """Left-main/LAD subtree of the nnU-Net prediction on the reference frame (largest component in a polygon)."""
    seq, lum = cfg["sequence"], cfg["lumen"]
    mask = load_prediction(cfg, seq["case"], seq["frames"][lum["reference_phase"]])
    polygon = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(polygon, [np.array(lum["reference_polygon"], np.int32)], 1)
    labels, count = ndi.label(mask & (polygon > 0), EIGHT)
    if not count:
        raise RuntimeError("Reference polygon contains no predicted vessel")
    largest = 1 + int(np.argmax(ndi.sum(np.ones_like(labels), labels, range(1, count + 1))))
    return ndi.binary_fill_holes(labels == largest)


def propagate_lumen(cfg: dict, frames: np.ndarray, reference: np.ndarray, target: int) -> tuple[np.ndarray, dict]:
    """Warp the reference mask to `target` and test whether its centerline lies on dark structures."""
    seq, lum = cfg["sequence"], cfg["lumen"]
    ref_index = seq["frames"][lum["reference_phase"]]
    sigma, kernel = lum["flow_smoothing_px"], seq["blackhat_kernel_px"]
    if target == ref_index:
        warped, shift = reference.copy(), np.zeros((1, 2))
    else:
        back = flow(frames[target], frames[ref_index], sigma)
        gx, gy = np.meshgrid(np.arange(back.shape[1]), np.arange(back.shape[0]))
        warped = cv2.remap(reference.astype(np.float32), (gx + back[..., 0]).astype(np.float32),
                           (gy + back[..., 1]).astype(np.float32), cv2.INTER_LINEAR) > 0.5
        shift = back[warped]
    ys, xs = np.nonzero(skeletonize(warped))
    ridge = blackhat(frames[target], kernel)
    sample = lambda dx, dy: float(ndi.map_coordinates(ridge, [ys + dy, xs + dx], order=1, mode="nearest").mean())
    on, control = sample(0, 0), float(np.mean([sample(*s) for s in lum["control_shifts"]]))
    norm = np.linalg.norm(shift, axis=1)
    return warped, {
        "centerline_darkness": round(on, 2), "shifted_control_darkness": round(control, 2),
        "ratio": round(on / control, 2), "alignment_supported": bool(on / control >= lum["alignment_min_ratio"]),
        "mean_displacement_px": round(float(norm.mean()), 1), "max_displacement_px": round(float(norm.max()), 1),
    }


def local_contrast(cfg: dict, gray: np.ndarray, lumen: np.ndarray) -> np.ndarray:
    """ln(local background / lumen intensity) inside `lumen`; NaN outside. Uncalibrated intensity proxy."""
    lum = cfg["lumen"]
    inner, outer = lum["background_ring_px"]
    distance = ndi.distance_transform_edt(~lumen)
    ring = (distance > inner) & (distance <= outer)
    for x0, y0, x1, y1 in lum["device_boxes"]:
        ring[y0:y1, x0:x1] = False
    image, sigma = gray.astype(np.float32), lum["contrast_window_sigma_px"]

    def local_mean(region):
        weight = region.astype(np.float32)
        return ndi.gaussian_filter(image * weight, sigma) / np.maximum(ndi.gaussian_filter(weight, sigma), 1e-4)

    signal = np.log(np.maximum(local_mean(ring), 1) / np.maximum(local_mean(lumen), 1))
    return np.where(lumen, signal, np.nan)


def contrast_noise_floor(cfg: dict, frames: np.ndarray, lumens: dict[int, np.ndarray]) -> float:
    """Upper percentile of the same measurement taken on displaced copies of the lumen (off the vessel)."""
    values = []
    for index, lumen in lumens.items():
        near = ndi.binary_dilation(lumen, iterations=4)
        for dx, dy in cfg["lumen"]["control_shifts"]:
            moved = ndi.shift(lumen.astype(np.uint8), (dy, dx), order=0) > 0
            signal = local_contrast(cfg, frames[index], moved)
            values.append(signal[moved & ~near])
    return float(np.percentile(np.concatenate(values), cfg["lumen"]["noise_floor_percentile"]))


# ---------------------------------------------------------------- drawing
def setup_style(cfg: dict) -> dict:
    s = cfg["style"]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in s["font_family"] if f in installed] or ["DejaVu Sans"]
    plt.rcParams.update({
        "font.family": fonts, "mathtext.fontset": "custom",
        "mathtext.rm": fonts[0], "mathtext.cal": fonts[0], "mathtext.it": f"{fonts[0]}:italic", "font.size": s["font_size"], "axes.titlesize": s["font_size"],
        "axes.labelsize": s["font_size"], "xtick.labelsize": s["small_size"], "ytick.labelsize": s["small_size"],
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "text.color": s["colors"]["ink"], "axes.labelcolor": s["colors"]["ink"],
        "axes.edgecolor": s["colors"]["ink"], "pdf.fonttype": 42, "figure.facecolor": "white",
        "svg.fonttype": "path" if s["svg_text_as_paths"] else "none", "svg.hashsalt": "chapter15",
    })
    return s["colors"]


def contrast_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("contrast", ["#FCE3C5", "#F5A94F", "#E08214", "#8A4300"])


class Canvas:
    """Places axes in inches measured from the top-left corner of the figure."""

    def __init__(self, size):
        self.w, self.h = size
        self.fig = plt.figure(figsize=size)

    def axes(self, x, y, w, h, frame=False):
        ax = self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h])
        if not frame:
            ax.set_xticks([]), ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
                spine.set_color("#888888")
        return ax

    def text(self, x, y, s, **kw):
        return self.fig.text(x / self.w, 1 - y / self.h, s, **{"va": "center", "ha": "left", **kw})

    def heading(self, x, y, label, title, style):
        self.text(x, y, f"({label})", weight="bold", size=style["panel_label_size"])
        self.text(x + 0.27, y, title, weight="bold", size=style["title_size"])


def show_gray(ax, gray, crop, display):
    """Show a frame in image_box coordinates, limited to `crop`, with a fixed gray window."""
    x0, y0, x1, y1 = crop
    ax.imshow(gray[y0:y1, x0:x1], cmap="gray", vmin=display[0], vmax=display[1],
              extent=(x0 - .5, x1 - .5, y1 - .5, y0 - .5), aspect="auto")
    ax.set_xlim(x0, x1), ax.set_ylim(y1, y0)


def show_mask(ax, mask, crop, fill, edge=None, dashed=False, alpha=1.0):
    """Vector mask outline/fill in image_box coordinates."""
    x0, y0, x1, y1 = crop
    smooth = ndi.gaussian_filter(mask.astype(float), 0.8)
    if fill:
        ax.contourf(smooth, levels=[0.5, 2], colors=[fill], alpha=alpha)
    if edge:
        ax.contour(smooth, levels=[0.5], colors=[edge], linewidths=0.6, linestyles="--" if dashed else "-")
    ax.set_xlim(x0, x1), ax.set_ylim(y1, y0)


def export(cfg: dict, fig, name: str) -> None:
    folder = out_dir(cfg)
    fig.savefig(folder / f"{name}.pdf", metadata={"Title": name, "Creator": None, "Producer": None, "CreationDate": None})
    fig.savefig(folder / f"{name}.svg", metadata={"Title": name, "Date": None, "Creator": None})
    fig.savefig(folder / f"{name}.png", dpi=cfg["style"]["png_dpi"], metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {cfg['paths']['output_dir']}/{name}.pdf/.svg/.png")
