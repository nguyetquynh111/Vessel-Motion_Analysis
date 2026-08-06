#!/usr/bin/env python3
"""Segmentation-guided coronary motion analysis from angiography video.

Pipeline order:
1. Load MP4 video
2. Convert frames to grayscale
3. Preprocess frames
4. Run real vessel segmentation on every frame
5. Post-process masks
6. Compute dense optical flow on the full frame for each pair (t, t+1)
7. Restrict optical flow using vessel mask intersection: mask_t AND mask_t+1
8. Aggregate vessel motion into a scalar signal
9. Smooth the temporal signal
10. Compute motion metrics
11. Generate visualizations
12. Save outputs
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.signal import find_peaks, savgol_filter
from skimage.exposure import rescale_intensity
from skimage.filters import threshold_otsu
from skimage.measure import find_contours, label, regionprops
from skimage.morphology import remove_small_objects

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Segmentation-guided coronary motion analysis from angiography video."
    )

    parser.add_argument("--input_video", required=True, help="Path to the input MP4 video.")
    parser.add_argument("--output_dir", required=True, help="Directory for output CSVs, plots, and overlays.")

    parser.add_argument("--dataset_name", required=True, help="nnU-Net dataset name, e.g. Dataset001_Coronary.")
    parser.add_argument("--config", required=True, help="nnU-Net configuration, e.g. 2d.")
    parser.add_argument("--trainer", required=True, help="nnU-Net trainer name.")
    parser.add_argument("--plans", required=True, help="nnU-Net plans name.")
    parser.add_argument("--checkpoint", required=True, help="nnU-Net checkpoint filename.")
    parser.add_argument("--folds", nargs="+", required=True, help="nnU-Net folds, e.g. --folds 0.")

    parser.add_argument("--min_component_size", required=True, type=int, help="Minimum component size to keep.")
    parser.add_argument(
        "--smoothing_method",
        required=True,
        choices=["moving_average", "savitzky_golay"],
        help="Signal smoothing method.",
    )
    parser.add_argument("--smoothing_window", required=True, type=int, help="Smoothing window size.")
    parser.add_argument("--savgol_polyorder", required=True, type=int, help="Savitzky-Golay polynomial order.")
    parser.add_argument(
        "--direction_magnitude_threshold",
        required=True,
        type=float,
        help="Minimum motion magnitude to include in directional consistency calculations.",
    )

    parser.add_argument("--fps_override", type=float, help="Override video FPS.")

    parser.add_argument("--clahe_clip_limit", type=float, default=2.0, help="CLAHE clip limit.")
    parser.add_argument("--clahe_tile_grid_size", type=int, default=8, help="CLAHE tile grid size.")
    parser.add_argument("--gaussian_sigma", type=float, default=1.0, help="Gaussian sigma.")

    parser.add_argument("--farneback_pyr_scale", type=float, default=0.5)
    parser.add_argument("--farneback_levels", type=int, default=3)
    parser.add_argument("--farneback_winsize", type=int, default=15)
    parser.add_argument("--farneback_iterations", type=int, default=3)
    parser.add_argument("--farneback_poly_n", type=int, default=5)
    parser.add_argument("--farneback_poly_sigma", type=float, default=1.2)
    parser.add_argument("--farneback_flags", type=int, default=0)
    parser.add_argument(
        "--flow_magnitude_threshold",
        type=float,
        default=0.0,
        help="Suppress optical-flow vectors whose magnitude is below this threshold.",
    )

    parser.add_argument(
        "--segmentation_work_dir",
        help="Directory for intermediate nnU-Net input and prediction files.",
    )
    parser.add_argument(
        "--keep_segmentation_intermediates",
        action="store_true",
        default=False,
        help="Keep temporary nnU-Net input and prediction files (default: False).",
    )
    parser.add_argument(
        "--npp",
        type=int,
        default=1,
        help="Number of nnU-Net preprocessing worker processes.",
    )
    parser.add_argument(
        "--nps",
        type=int,
        default=1,
        help="Number of nnU-Net segmentation export worker processes.",
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu", "mps"],
        help="Optional nnU-Net inference device override.",
    )
    parser.add_argument(
        "--disable_tta",
        action="store_true",
        default=False,
        help="Disable nnU-Net test-time augmentation.",
    )
    parser.add_argument(
        "--disable_progress_bar",
        action="store_true",
        default=False,
        help="Disable nnU-Net progress bars for non-interactive runs.",
    )

    parser.add_argument("--peak_prominence", type=float, default=0.0, help="Peak prominence for peak counting.")
    parser.add_argument("--peak_distance", type=int, default=1, help="Minimum distance between detected peaks.")
    parser.add_argument(
        "--stable_window_min_area_threshold",
        type=float,
        default=1000.0,
        help="Minimum vessel area required for a frame to be considered stable.",
    )
    parser.add_argument(
        "--stable_window_max_relative_area_change",
        type=float,
        default=0.2,
        help="Maximum allowed relative vessel-area change for a stable frame.",
    )
    parser.add_argument(
        "--stable_window_min_mask_iou",
        type=float,
        default=0.3,
        help="Minimum consecutive-mask IoU required for a stable frame.",
    )
    parser.add_argument(
        "--stable_window_consecutive_frames",
        type=int,
        default=5,
        help="Number of consecutive stable frames required to define the valid temporal window.",
    )

    parser.add_argument("--arrow_step", type=int, default=24, help="Sampling stride for sparse flow arrows.")
    parser.add_argument("--arrow_scale", type=float, default=3.0, help="Scale factor for flow arrows.")
    parser.add_argument("--arrow_thickness", type=int, default=1, help="Arrow line thickness.")
    parser.add_argument(
        "--overlay_stride",
        type=int,
        default=1,
        help="Save every Nth overlay image into overlay_images/ while always writing full overlay video.",
    )

    args = parser.parse_args()

    if args.min_component_size < 0:
        parser.error("--min_component_size must be >= 0")
    if args.smoothing_window < 1:
        parser.error("--smoothing_window must be >= 1")
    if args.savgol_polyorder < 0:
        parser.error("--savgol_polyorder must be >= 0")
    if args.direction_magnitude_threshold < 0:
        parser.error("--direction_magnitude_threshold must be >= 0")
    if args.flow_magnitude_threshold < 0:
        parser.error("--flow_magnitude_threshold must be >= 0")
    if args.stable_window_min_area_threshold < 0:
        parser.error("--stable_window_min_area_threshold must be >= 0")
    if args.stable_window_max_relative_area_change < 0:
        parser.error("--stable_window_max_relative_area_change must be >= 0")
    if args.stable_window_min_mask_iou < 0:
        parser.error("--stable_window_min_mask_iou must be >= 0")
    if args.stable_window_consecutive_frames < 1:
        parser.error("--stable_window_consecutive_frames must be >= 1")
    if args.npp < 1:
        parser.error("--npp must be >= 1")
    if args.nps < 1:
        parser.error("--nps must be >= 1")
    if args.arrow_step < 1:
        parser.error("--arrow_step must be >= 1")
    if args.overlay_stride < 1:
        parser.error("--overlay_stride must be >= 1")

    return args


def build_subprocess_env() -> Dict[str, str]:
    """Build subprocess environment for nnU-Net inference."""
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    repo_path = str(PROJECT_ROOT)
    env["PYTHONPATH"] = repo_path if not existing else os.pathsep.join([repo_path, existing])
    env.setdefault("nnUNet_raw", str(PROJECT_ROOT / "nnUNet_raw"))
    env.setdefault("nnUNet_preprocessed", str(PROJECT_ROOT / "nnUNet_preprocessed"))
    env.setdefault("nnUNet_results", str(PROJECT_ROOT / "nnUNet_results"))
    Path(env["nnUNet_raw"]).mkdir(parents=True, exist_ok=True)
    Path(env["nnUNet_preprocessed"]).mkdir(parents=True, exist_ok=True)
    return env


def resolve_model_directory(args: argparse.Namespace) -> Path:
    """Resolve the trained nnU-Net model directory from runtime arguments."""
    return PROJECT_ROOT / "nnUNet_results" / args.dataset_name / f"{args.trainer}__{args.plans}__{args.config}"


def validate_model_assets(args: argparse.Namespace) -> None:
    """Fail early if the trained nnU-Net model assets are incomplete."""
    model_dir = resolve_model_directory(args)
    required_files = [
        model_dir / "plans.json",
        model_dir / "dataset.json",
        model_dir / "dataset_fingerprint.json",
    ]
    required_files.extend(model_dir / f"fold_{fold}" / args.checkpoint for fold in args.folds)

    missing_files = [path for path in required_files if not path.exists()]
    if missing_files:
        missing_text = "\n".join(str(path) for path in missing_files)
        raise FileNotFoundError(f"Missing nnU-Net model asset(s):\n{missing_text}")


def ensure_uint8(frame: np.ndarray) -> np.ndarray:
    """Convert a numeric image to uint8 safely."""
    frame = np.nan_to_num(frame, nan=0.0, posinf=255.0, neginf=0.0)
    if frame.dtype == np.uint8:
        return frame
    frame = rescale_intensity(frame.astype(np.float32), out_range=(0, 255))
    return frame.astype(np.uint8)


def load_video_frames(input_video: Path, fps_override: float | None = None) -> Tuple[List[np.ndarray], float]:
    """Load color frames from the input video in temporal order."""
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_video}")

    fps = fps_override if fps_override is not None else float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
        fps = 30.0

    color_frames: List[np.ndarray] = []
    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame is None or frame.size == 0:
            print(f"[WARN] Skipping unreadable frame at index {frame_index}")
            frame_index += 1
            continue
        color_frames.append(frame)
        frame_index += 1

    cap.release()

    if len(color_frames) < 2:
        raise RuntimeError(
            f"Too few valid frames remain after loading {input_video}. Need at least 2, got {len(color_frames)}."
        )

    return color_frames, fps


def convert_frames_to_grayscale(color_frames: List[np.ndarray]) -> List[np.ndarray]:
    """Convert loaded color frames to grayscale."""
    gray_frames = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in color_frames]
    if len(gray_frames) < 2:
        raise RuntimeError(f"Too few valid grayscale frames remain. Need at least 2, got {len(gray_frames)}.")
    return gray_frames


def preprocess_frame(frame: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    """Apply fixed preprocessing to one grayscale frame.

    Pipeline:
    1) normalize intensity
    2) CLAHE (contrast enhancement)
    3) Gaussian blur (noise reduction)
    """
    processed = frame.astype(np.float32)
    processed = rescale_intensity(processed, out_range=(0, 255))

    processed = ensure_uint8(processed)

    clahe = cv2.createCLAHE(
        clipLimit=args.clahe_clip_limit,
        tileGridSize=(args.clahe_tile_grid_size, args.clahe_tile_grid_size),
    )
    processed = clahe.apply(processed)

    processed = cv2.GaussianBlur(
        processed,
        ksize=(0, 0),
        sigmaX=args.gaussian_sigma,
        sigmaY=args.gaussian_sigma,
    )

    return ensure_uint8(processed)


def preprocess_frames(gray_frames: List[np.ndarray], args: argparse.Namespace) -> List[np.ndarray]:
    """Preprocess all grayscale frames."""
    return [preprocess_frame(frame, args) for frame in gray_frames]


def save_frame_as_nifti(frame: np.ndarray, output_path: Path) -> None:
    """Save one preprocessed frame as a NIfTI image for nnU-Net inference."""
    image = sitk.GetImageFromArray(frame.astype(np.float32))
    sitk.WriteImage(image, str(output_path))


def load_mask_from_nifti(mask_path: Path) -> np.ndarray:
    """Load one predicted nnU-Net mask from NIfTI."""
    mask = sitk.GetArrayFromImage(sitk.ReadImage(str(mask_path)))
    return np.squeeze(mask).astype(np.float32)


def segment_vessel_frames(preprocessed_frames: List[np.ndarray], args: argparse.Namespace) -> List[np.ndarray]:
    """Run the trained nnU-Net vessel segmentation model on every frame."""
    validate_model_assets(args)

    if args.segmentation_work_dir:
        work_dir = Path(args.segmentation_work_dir).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="coronary_segmentation_"))
        cleanup = not args.keep_segmentation_intermediates

    input_dir = work_dir / "images"
    output_dir = work_dir / "predictions"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        for idx, frame in enumerate(preprocessed_frames):
            save_frame_as_nifti(frame, input_dir / f"frame_{idx:06d}_0000.nii.gz")

        cmd = [
            "nnUNetv2_predict",
            "-d",
            args.dataset_name,
            "-i",
            str(input_dir),
            "-o",
            str(output_dir),
            "-c",
            args.config,
            "-f",
            *args.folds,
            "-tr",
            args.trainer,
            "-p",
            args.plans,
            "-chk",
            args.checkpoint,
            "-npp",
            str(args.npp),
            "-nps",
            str(args.nps),
        ]
        if args.device:
            cmd.extend(["-device", args.device])
        if args.disable_tta:
            cmd.append("--disable_tta")
        if args.disable_progress_bar:
            cmd.append("--disable_progress_bar")
        print("Running:", " ".join(cmd))

        try:
            subprocess.run(cmd, check=True, env=build_subprocess_env())
        except FileNotFoundError as exc:
            raise RuntimeError("nnUNetv2_predict was not found in PATH. Activate the correct environment.") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"nnU-Net inference failed with exit code {exc.returncode}.") from exc

        masks: List[np.ndarray] = []
        for idx in range(len(preprocessed_frames)):
            pred_path = output_dir / f"frame_{idx:06d}.nii.gz"
            if not pred_path.exists():
                raise FileNotFoundError(f"Missing segmentation output for frame {idx}: {pred_path}")
            mask = load_mask_from_nifti(pred_path)
            if mask.shape != preprocessed_frames[idx].shape:
                raise RuntimeError(
                    f"Prediction shape mismatch for frame {idx}: expected {preprocessed_frames[idx].shape}, got {mask.shape}."
                )
            masks.append(mask)

        return masks
    finally:
        if cleanup and work_dir.exists():
            shutil.rmtree(work_dir)


def robust_binarize_mask(mask: np.ndarray) -> np.ndarray:
    """Robustly binarize a predicted mask."""
    arr = np.squeeze(mask).astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)

    unique_values = np.unique(arr)
    if unique_values.size <= 2 and set(unique_values.tolist()).issubset({0.0, 1.0}):
        return arr.astype(bool)

    try:
        threshold = threshold_otsu(arr)
    except ValueError:
        threshold = 0.5
    return arr >= threshold


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component in a binary mask."""
    labeled = label(mask, connectivity=2)
    if labeled.max() == 0:
        return mask.astype(bool)
    props = regionprops(labeled)
    largest_label = max(props, key=lambda item: item.area).label
    return labeled == largest_label


def post_process_mask(mask: np.ndarray, min_component_size: int) -> Tuple[np.ndarray, Dict[str, float]]:
    """Binarize, clean, keep the largest component, and derive a skeleton.

    The returned mask remains the full cleaned vessel region. Skeletonization is computed
    as a derived representation so motion and area statistics stay tied to vessel area
    rather than centerline length.
    """
    binary = robust_binarize_mask(mask)
    binary = remove_small_objects(binary, min_size=min_component_size)
    binary = keep_largest_component(binary)
    cleaned = binary.astype(np.uint8)
    component_count = int(label(cleaned.astype(bool), connectivity=2).max())
    stats = {
        "vessel_area": float(cleaned.sum()),
        "component_count": float(component_count),
    }
    return cleaned, stats


def post_process_masks(masks: List[np.ndarray], min_component_size: int) -> Tuple[List[np.ndarray], List[Dict[str, float]]]:
    """Post-process all predicted masks."""
    cleaned_masks: List[np.ndarray] = []
    mask_stats: List[Dict[str, float]] = []
    for mask in masks:
        cleaned_mask, stats = post_process_mask(mask, min_component_size)
        cleaned_masks.append(cleaned_mask)
        mask_stats.append(stats)
    return cleaned_masks, mask_stats


def compute_optical_flow(frame_t: np.ndarray, frame_t1: np.ndarray, args: argparse.Namespace) -> Dict[str, np.ndarray]:
    """Compute dense Farneback optical flow on the full frame."""
    flow = cv2.calcOpticalFlowFarneback(
        prev=frame_t,
        next=frame_t1,
        flow=None,
        pyr_scale=args.farneback_pyr_scale,
        levels=args.farneback_levels,
        winsize=args.farneback_winsize,
        iterations=args.farneback_iterations,
        poly_n=args.farneback_poly_n,
        poly_sigma=args.farneback_poly_sigma,
        flags=args.farneback_flags,
    )
    dx = flow[..., 0]
    dy = flow[..., 1]
    magnitude, angle = cv2.cartToPolar(dx, dy, angleInDegrees=False)
    if args.flow_magnitude_threshold > 0:
        low_motion = magnitude < args.flow_magnitude_threshold
        dx = dx.copy()
        dy = dy.copy()
        angle = angle.copy()
        dx[low_motion] = 0.0
        dy[low_motion] = 0.0
        magnitude[low_motion] = 0.0
        angle[low_motion] = 0.0
    return {"dx": dx, "dy": dy, "magnitude": magnitude, "angle": angle}


def compute_all_optical_flow(frames: List[np.ndarray], args: argparse.Namespace) -> List[Dict[str, np.ndarray]]:
    """Compute full-frame optical flow for every consecutive frame pair."""
    flows: List[Dict[str, np.ndarray]] = []
    for idx in range(len(frames) - 1):
        flows.append(compute_optical_flow(frames[idx], frames[idx + 1], args))
    return flows


def restrict_flow_to_vessel_intersection(
    flow: Dict[str, np.ndarray],
    mask_t: np.ndarray,
    mask_t1: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Restrict full-frame flow to the intersection of mask_t and mask_t+1."""
    valid_mask = np.logical_and(mask_t.astype(bool), mask_t1.astype(bool))
    restricted = {key: np.where(valid_mask, value, 0.0) for key, value in flow.items()}
    restricted["valid_mask"] = valid_mask
    return restricted


def restrict_all_flows(flows: List[Dict[str, np.ndarray]], masks: List[np.ndarray]) -> List[Dict[str, np.ndarray]]:
    """Restrict all flows using pairwise vessel-mask intersections."""
    restricted_flows: List[Dict[str, np.ndarray]] = []
    for idx, flow in enumerate(flows):
        restricted_flows.append(restrict_flow_to_vessel_intersection(flow, masks[idx], masks[idx + 1]))
    return restricted_flows


def aggregate_motion_values(values: np.ndarray, method: str) -> float:
    """Aggregate motion magnitudes with the selected method."""
    if method == "mean":
        return float(np.mean(values))
    if method == "median":
        return float(np.median(values))
    if method == "max":
        return float(np.max(values))
    if method == "p90":
        return float(np.percentile(values, 90))
    raise ValueError(f"Unknown aggregation method: {method}")


def compute_motion_entropy(values: np.ndarray, bins: int = 32) -> float:
    """Compute entropy of motion magnitudes."""
    if values.size == 0:
        return 0.0
    hist, _ = np.histogram(values, bins=bins, density=False)
    total = hist.sum()
    if total <= 0:
        return 0.0
    probs = hist.astype(np.float64) / float(total)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def directional_consistency_from_angles(angles: np.ndarray, weights: np.ndarray) -> float:
    """Compute directional consistency from angles and weights."""
    if angles.size == 0 or weights.size == 0:
        return 0.0
    denom = float(np.sum(weights))
    if denom <= 0:
        return 0.0
    resultant = np.sum(weights * np.exp(1j * angles)) / denom
    return float(np.abs(resultant))


def angular_variance_from_consistency(consistency: float) -> float:
    """Derive angular variance from directional consistency."""
    return float(1.0 - consistency)


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute IoU between two binary masks."""
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    intersection = np.logical_and(a, b).sum()
    return float(intersection / union)


def aggregate_motion_features(
    restricted_flows: List[Dict[str, np.ndarray]],
    masks: List[np.ndarray],
    mask_stats: List[Dict[str, float]],
    fps: float,
    direction_magnitude_threshold: float,
) -> pd.DataFrame:
    """Aggregate pairwise vessel-restricted motion into framewise features."""
    rows: List[Dict[str, float]] = []

    for idx, restricted_flow in enumerate(restricted_flows):
        valid_mask = restricted_flow["valid_mask"]
        valid_area = float(valid_mask.sum())

        dx_values = restricted_flow["dx"][valid_mask]
        dy_values = restricted_flow["dy"][valid_mask]
        magnitude_values = restricted_flow["magnitude"][valid_mask]
        angle_values = restricted_flow["angle"][valid_mask]

        if valid_area == 0 or magnitude_values.size == 0:
            motion_scalar = 0.0
            mean_dx = 0.0
            mean_dy = 0.0
            consistency = 0.0
            angular_variance = angular_variance_from_consistency(consistency)
            motion_entropy = 0.0
        else:
            # Use sum/area to represent total motion per unit vessel area
            motion_scalar = float(np.sum(magnitude_values) / (valid_area + 1e-6))
            mean_dx = float(np.mean(dx_values))
            mean_dy = float(np.mean(dy_values))

            directional_mask = magnitude_values > direction_magnitude_threshold
            direction_angles = angle_values[directional_mask]
            direction_weights = magnitude_values[directional_mask]
            consistency = directional_consistency_from_angles(direction_angles, direction_weights)
            angular_variance = angular_variance_from_consistency(consistency)
            motion_entropy = compute_motion_entropy(magnitude_values)

        rows.append(
            {
                "frame_index": idx,
                "time_sec": idx / fps if fps > 0 else float(idx),
                "motion_signal_raw": motion_scalar,
                "mean_dx": mean_dx,
                "mean_dy": mean_dy,
                "directional_consistency": consistency,
                "angular_variance": angular_variance,
                "motion_entropy": motion_entropy,
                "mask_iou_next": compute_mask_iou(masks[idx], masks[idx + 1]),
                "vessel_area": valid_area,
                "component_count": float(mask_stats[idx]["component_count"]),
            }
        )

    return pd.DataFrame(rows)


def build_temporal_signal(framewise_df: pd.DataFrame) -> pd.DataFrame:
    """Build the raw temporal motion signal."""
    signal_df = framewise_df.loc[:, ["frame_index", "time_sec", "motion_signal_raw"]].copy()
    return signal_df.reset_index(drop=True)


def interpolate_nan_values(values: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaN values while preserving array length."""
    arr = np.asarray(values, dtype=np.float64).copy()
    if arr.size == 0:
        return arr

    valid_mask = np.isfinite(arr)
    if np.all(valid_mask):
        return arr
    if not np.any(valid_mask):
        return np.zeros_like(arr)

    x = np.arange(arr.size, dtype=np.float64)
    arr[~valid_mask] = np.interp(x[~valid_mask], x[valid_mask], arr[valid_mask])
    return arr


def suppress_motion_outliers(framewise_df: pd.DataFrame) -> pd.DataFrame:
    """Clamp extreme motion spikes and suppress statistical outliers."""
    if "motion_signal_raw" not in framewise_df.columns:
        return framewise_df

    cleaned_df = framewise_df.copy()
    motion = cleaned_df["motion_signal_raw"].to_numpy(dtype=np.float64)
    if motion.size == 0:
        return cleaned_df

    motion = np.nan_to_num(motion, nan=0.0, posinf=0.0, neginf=0.0)
    valid_positive = motion[motion > 0]
    if valid_positive.size == 0:
        cleaned_df["motion_signal_raw"] = np.maximum(motion, 0.0)
        return cleaned_df

    percentile_99 = float(np.percentile(valid_positive, 99))
    motion = np.clip(motion, 0.0, percentile_99)

    clipped_positive = motion[motion > 0]
    mean_value = float(np.mean(clipped_positive))
    std_value = float(np.std(clipped_positive))
    if std_value > 0:
        outlier_threshold = mean_value + 3.0 * std_value
        motion[motion > outlier_threshold] = np.nan
        motion = interpolate_nan_values(motion)

    cleaned_df["motion_signal_raw"] = motion
    return cleaned_df


def longest_true_segment(mask: np.ndarray) -> Tuple[int | None, int | None]:
    """Return the longest contiguous True segment as inclusive indices."""
    if mask.size == 0 or not np.any(mask):
        return None, None

    best_start: int | None = None
    best_end: int | None = None
    current_start: int | None = None

    for idx, value in enumerate(mask):
        if value and current_start is None:
            current_start = idx
        elif not value and current_start is not None:
            current_end = idx - 1
            if best_start is None or (current_end - current_start) > (best_end - best_start):
                best_start = current_start
                best_end = current_end
            current_start = None

    if current_start is not None:
        current_end = mask.size - 1
        if best_start is None or (current_end - current_start) > (best_end - best_start):
            best_start = current_start
            best_end = current_end

    return best_start, best_end


def expand_window_around_center(start_idx: int, end_idx: int, target_length: int, num_frames: int) -> Tuple[int, int]:
    """Expand a window around its center while staying inside bounds."""
    if num_frames <= 0:
        return 0, 0

    target_length = max(1, min(target_length, num_frames))
    center_idx = (start_idx + end_idx) // 2
    new_start = max(0, center_idx - target_length // 2)
    new_end = new_start + target_length - 1

    if new_end >= num_frames:
        new_end = num_frames - 1
        new_start = max(0, new_end - target_length + 1)

    return int(new_start), int(new_end)


def central_window(num_frames: int, minimum_length: int = 10) -> Tuple[int, int]:
    """Return a central fallback window covering roughly 60% of frames."""
    if num_frames <= 0:
        return 0, 0

    start_idx = int(0.2 * num_frames)
    end_idx = int(np.ceil(0.8 * num_frames)) - 1
    start_idx = max(0, min(start_idx, num_frames - 1))
    end_idx = max(start_idx, min(end_idx, num_frames - 1))

    current_length = end_idx - start_idx + 1
    if current_length < min(minimum_length, num_frames):
        start_idx, end_idx = expand_window_around_center(
            start_idx,
            end_idx,
            target_length=min(max(minimum_length, current_length), num_frames),
            num_frames=num_frames,
        )

    return start_idx, end_idx


def find_stable_window(vessel_area: np.ndarray) -> Tuple[int, int]:
    """Find a robust stable temporal window from vessel area and always return valid indices."""
    area = np.asarray(vessel_area, dtype=np.float64).reshape(-1)
    num_frames = int(area.size)
    if num_frames == 0:
        raise ValueError("Stable window detection requires at least one frame.")

    finite_mask = np.isfinite(area)
    if not np.any(finite_mask):
        raise ValueError("Stable window detection failed: vessel_area is completely unusable.")

    if not np.all(finite_mask):
        replacement = float(np.median(area[finite_mask]))
        area = np.where(finite_mask, area, replacement)

    smoothing_window = min(5, num_frames)
    kernel = np.ones(smoothing_window, dtype=np.float64) / float(smoothing_window)
    smoothed_area = np.convolve(area, kernel, mode="same")

    variance_window = min(5, num_frames)
    if num_frames <= variance_window:
        stability_score = np.ones(num_frames, dtype=np.float64) / (float(np.var(smoothed_area)) + 1e-6)
    else:
        local_variance = np.zeros(num_frames - variance_window + 1, dtype=np.float64)
        for idx in range(num_frames - variance_window + 1):
            window_values = smoothed_area[idx : idx + variance_window]
            local_variance[idx] = float(np.var(window_values))

        stability_score = 1.0 / (local_variance + 1e-6)
        pad_width = num_frames - stability_score.size
        if pad_width > 0:
            stability_score = np.pad(stability_score, (0, pad_width), mode="edge")

    score_min = float(np.min(stability_score))
    denom = float(np.max(stability_score) - score_min + 1e-8)
    stability_score = (stability_score - score_min) / denom

    start_idx: int | None = None
    end_idx: int | None = None
    threshold = 0.5
    stable_mask = stability_score > threshold
    start_idx, end_idx = longest_true_segment(stable_mask)

    if start_idx is None or end_idx is None:
        threshold = 0.3
        stable_mask = stability_score > threshold
        start_idx, end_idx = longest_true_segment(stable_mask)
        if start_idx is not None and end_idx is not None:
            print("[WARN] Using relaxed threshold or central window fallback")

    if start_idx is None or end_idx is None:
        print("[WARN] Using relaxed threshold or central window fallback")
        start_idx, end_idx = central_window(num_frames)

    segment_length = end_idx - start_idx + 1
    minimum_length = min(10, num_frames)
    if segment_length < minimum_length:
        print("[WARN] Stable segment too short, using central fallback")
        start_idx, end_idx = central_window(num_frames, minimum_length=minimum_length)
        segment_length = end_idx - start_idx + 1

    print(f"[INFO] Stable temporal window: start_idx={start_idx}, end_idx={end_idx}, length={segment_length}")
    return int(start_idx), int(end_idx)


def apply_stable_temporal_window(framewise_df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Mask unstable frames outside the valid window while preserving sequence length."""
    vessel_area = framewise_df["vessel_area"].to_numpy(dtype=np.float64)
    start_idx, end_idx = find_stable_window(vessel_area)

    masked_df = framewise_df.copy()

    stable_window_mask = np.zeros(len(framewise_df), dtype=np.float64)
    stable_window_mask[start_idx : end_idx + 1] = 1.0
    masked_df["stable_condition"] = stable_window_mask.copy()
    masked_df["stable_window_mask"] = stable_window_mask

    motion_columns = [
        "motion_signal_raw",
        "mean_dx",
        "mean_dy",
        "directional_consistency",
        "angular_variance",
        "motion_entropy",
    ]
    for column in motion_columns:
        masked_df[column] = masked_df[column].to_numpy(dtype=np.float64) * stable_window_mask

    return masked_df.reset_index(drop=True)


def filter_signal_to_stable_window(signal_df: pd.DataFrame, framewise_df: pd.DataFrame) -> pd.DataFrame:
    """Filter the signal to the stable temporal window before smoothing."""
    if "stable_window_mask" not in framewise_df.columns:
        return signal_df.reset_index(drop=True)

    stable_window_mask = framewise_df["stable_window_mask"].to_numpy(dtype=bool)
    if stable_window_mask.size != len(signal_df):
        return signal_df.reset_index(drop=True)

    return signal_df.loc[stable_window_mask].reset_index(drop=True)


def smooth_signal(signal_df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Always compute a smoothed signal."""
    smoothed_df = signal_df.loc[:, ["frame_index", "time_sec"]].copy()
    values = signal_df["motion_signal_raw"].to_numpy(dtype=np.float64)

    if values.size == 0:
        smoothed_df["motion_signal_smoothed"] = np.array([], dtype=np.float64)
        return smoothed_df

    if args.smoothing_method == "moving_average":
        window = max(1, int(args.smoothing_window))
        kernel = np.ones(window, dtype=np.float64) / float(window)
        smoothed = np.convolve(values, kernel, mode="same")
    elif args.smoothing_method == "savitzky_golay":
        window = max(3, int(args.smoothing_window))
        if window % 2 == 0:
            window += 1
        if values.size < window:
            window = values.size if values.size % 2 == 1 else max(3, values.size - 1)
        if window % 2 == 0:
            window += 1
        if window > values.size:
            window = values.size if values.size % 2 == 1 else values.size - 1
        if window < 3 or window <= args.savgol_polyorder:
            smoothed = values.copy()
        else:
            smoothed = savgol_filter(values, window_length=window, polyorder=args.savgol_polyorder, mode="interp")
    else:
        raise ValueError(f"Unknown smoothing method: {args.smoothing_method}")

    smoothed_df["motion_signal_smoothed"] = smoothed
    return smoothed_df


def resolve_peak_distance_frames(args: argparse.Namespace, fps: float) -> int:
    """Use an fps-aware minimum distance for peak detection."""
    fps_distance = int(np.ceil(max(0.0, fps) * 0.3))
    return max(1, int(args.peak_distance), fps_distance)


def safe_stat(func, values: np.ndarray, default: float = float("nan")) -> float:
    """Safely compute a statistic on a numpy array."""
    if values.size == 0:
        return default
    return float(func(values))


def normalize_signal_for_frequency(signal: np.ndarray) -> np.ndarray:
    """Demean and standard-deviation-normalize a signal before FFT."""
    if signal.size == 0:
        return signal
    demeaned = signal - np.mean(signal)
    std = float(np.std(demeaned))
    if std > 0:
        return demeaned / std
    return demeaned


def dominant_frequency(signal: np.ndarray, fps: float) -> float:
    """Compute dominant frequency from the normalized signal FFT."""
    if signal.size < 2 or fps <= 0:
        return float("nan")
    normalized = normalize_signal_for_frequency(signal)
    spectrum = np.fft.rfft(normalized)
    freqs = np.fft.rfftfreq(normalized.size, d=1.0 / fps)
    if freqs.size <= 1:
        return float("nan")
    power = np.abs(spectrum) ** 2
    power[0] = 0.0
    return float(freqs[np.argmax(power)])


def autocorrelation_periodicity(signal: np.ndarray, fps: float) -> float:
    """Estimate periodicity from autocorrelation."""
    if signal.size < 3 or fps <= 0:
        return float("nan")
    normalized = normalize_signal_for_frequency(signal)
    if np.allclose(normalized, 0.0):
        return float("nan")
    corr = np.correlate(normalized, normalized, mode="full")
    corr = corr[corr.size // 2 :]
    corr[0] = 0.0
    min_lag = int(0.5 * fps)
    if min_lag >= corr.size:
        return float("nan")
    lag = int(np.argmax(corr[min_lag:]) + min_lag)
    if lag <= 0:
        return float("nan")
    return float(lag / fps)


def temporal_smoothness(signal: np.ndarray) -> float:
    """Compute a simple inverse-roughness smoothness score."""
    if signal.size < 2:
        return float("nan")
    roughness = float(np.mean(np.abs(np.diff(signal))))
    return float(1.0 / (1.0 + roughness))


def compute_metrics(
    signal_df: pd.DataFrame,
    smoothed_df: pd.DataFrame,
    framewise_df: pd.DataFrame,
    mask_stats: List[Dict[str, float]],
    fps: float,
    args: argparse.Namespace,
) -> pd.DataFrame:
    """Compute computational motion descriptors. These are not clinically validated metrics."""
    stable_window_mask = None
    if "stable_window_mask" in framewise_df.columns:
        stable_window_mask = framewise_df["stable_window_mask"].to_numpy(dtype=bool)

    raw_signal = signal_df["motion_signal_raw"].to_numpy(dtype=np.float64)
    smoothed_signal = smoothed_df["motion_signal_smoothed"].to_numpy(dtype=np.float64)
    if stable_window_mask is not None and stable_window_mask.size == raw_signal.size:
        raw_signal = raw_signal[stable_window_mask]
        smoothed_signal = smoothed_signal[stable_window_mask]

    mean_motion = safe_stat(np.mean, raw_signal)
    std_motion = safe_stat(np.std, raw_signal)

    peaks, _ = find_peaks(
        smoothed_signal,
        distance=resolve_peak_distance_frames(args, fps),
        prominence=float(args.peak_prominence),
    )
    peak_intervals = np.diff(peaks) / fps if peaks.size >= 2 and fps > 0 else np.array([], dtype=np.float64)

    mean_dx = framewise_df["mean_dx"].to_numpy(dtype=np.float64)
    mean_dy = framewise_df["mean_dy"].to_numpy(dtype=np.float64)
    directional_consistency = framewise_df["directional_consistency"].to_numpy(dtype=np.float64)
    angular_variance = framewise_df["angular_variance"].to_numpy(dtype=np.float64)
    motion_entropy = framewise_df["motion_entropy"].to_numpy(dtype=np.float64)
    mask_iou = framewise_df["mask_iou_next"].to_numpy(dtype=np.float64)
    per_frame_vessel_area = framewise_df["vessel_area"].to_numpy(dtype=np.float64)
    if stable_window_mask is not None and stable_window_mask.size == mean_dx.size:
        mean_dx = mean_dx[stable_window_mask]
        mean_dy = mean_dy[stable_window_mask]
        directional_consistency = directional_consistency[stable_window_mask]
        angular_variance = angular_variance[stable_window_mask]
        motion_entropy = motion_entropy[stable_window_mask]
        mask_iou = mask_iou[stable_window_mask]
        per_frame_vessel_area = per_frame_vessel_area[stable_window_mask]

    metrics = {
        "motion_mean": mean_motion,
        "motion_median": safe_stat(np.median, raw_signal),
        "motion_max": safe_stat(np.max, raw_signal),
        "motion_variance": safe_stat(np.var, raw_signal),
        "motion_std": std_motion,
        "motion_coefficient_of_variation": float(std_motion / mean_motion) if np.isfinite(mean_motion) and mean_motion != 0 else float("nan"),
        "temporal_amplitude": safe_stat(lambda x: np.max(x) - np.min(x), smoothed_signal),
        "dominant_frequency_hz": dominant_frequency(smoothed_signal, fps),
        "peak_count": float(peaks.size),
        "inter_peak_interval_mean_sec": safe_stat(np.mean, peak_intervals),
        "inter_peak_interval_std_sec": safe_stat(np.std, peak_intervals),
        "autocorrelation_periodicity_sec": autocorrelation_periodicity(smoothed_signal, fps),
        "signal_energy": safe_stat(lambda x: np.sum(np.square(x)), smoothed_signal),
        "temporal_smoothness": temporal_smoothness(smoothed_signal),
        "spatial_mean_dx": safe_stat(np.mean, mean_dx, default=0.0),
        "spatial_mean_dy": safe_stat(np.mean, mean_dy, default=0.0),
        "directional_consistency_mean": safe_stat(np.mean, directional_consistency, default=0.0),
        "angular_variance_mean": safe_stat(np.mean, angular_variance, default=0.0),
        "motion_entropy_mean": safe_stat(np.mean, motion_entropy, default=0.0),
        "vessel_area_mean": safe_stat(np.mean, per_frame_vessel_area, default=0.0),
        "vessel_area_variance": safe_stat(np.var, per_frame_vessel_area, default=0.0),
        "mask_iou_mean": safe_stat(np.mean, mask_iou, default=0.0),
    }

    return pd.DataFrame({"metric": list(metrics.keys()), "value": list(metrics.values())})


def draw_mask_contours(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Draw mask contours on a BGR image."""
    overlay = image.copy()
    contours = find_contours(mask.astype(np.float32), level=0.5)
    for contour in contours:
        contour = np.round(contour).astype(np.int32)
        if contour.shape[0] < 2:
            continue
        contour_xy = np.stack([contour[:, 1], contour[:, 0]], axis=1).reshape(-1, 1, 2)
        cv2.polylines(overlay, [contour_xy], isClosed=True, color=(0, 255, 0), thickness=1)
    return overlay


def draw_sparse_flow_arrows(
    image: np.ndarray,
    restricted_flow: Dict[str, np.ndarray],
    step: int,
    scale: float,
    thickness: int,
) -> np.ndarray:
    """Draw sparse flow arrows inside the valid vessel region."""
    overlay = image.copy()
    valid_mask = restricted_flow["valid_mask"]
    dx = restricted_flow["dx"]
    dy = restricted_flow["dy"]

    ys = np.arange(0, valid_mask.shape[0], step)
    xs = np.arange(0, valid_mask.shape[1], step)
    for y in ys:
        for x in xs:
            if not valid_mask[y, x]:
                continue
            end_point = (int(round(x + dx[y, x] * scale)), int(round(y + dy[y, x] * scale)))
            cv2.arrowedLine(
                overlay,
                (int(x), int(y)),
                end_point,
                color=(0, 0, 255),
                thickness=thickness,
                tipLength=0.3,
            )
    return overlay


def generate_visualizations(
    color_frames: List[np.ndarray],
    masks: List[np.ndarray],
    restricted_flows: List[Dict[str, np.ndarray]],
    signal_df: pd.DataFrame,
    smoothed_df: pd.DataFrame,
    args: argparse.Namespace,
) -> Dict[str, object]:
    """Generate figures, overlay images, and overlay video frames in memory."""
    motion_fig, motion_ax = plt.subplots(figsize=(10, 4))
    motion_ax.plot(signal_df["time_sec"], signal_df["motion_signal_raw"], label="Raw", linewidth=1.5)
    motion_ax.plot(smoothed_df["time_sec"], smoothed_df["motion_signal_smoothed"], label="Smoothed", linewidth=1.5)
    motion_ax.set_title("Coronary Motion Signal")
    motion_ax.set_xlabel("Time (s)")
    motion_ax.set_ylabel("Area-normalized vessel motion")
    motion_ax.grid(True, alpha=0.3)
    motion_ax.legend()
    motion_fig.tight_layout()

    hist_fig, hist_ax = plt.subplots(figsize=(8, 4))
    signal_values = signal_df["motion_signal_raw"].to_numpy(dtype=np.float64)
    hist_ax.hist(signal_values, bins=min(30, max(5, signal_values.size)), color="steelblue", edgecolor="black")
    hist_ax.set_title("Histogram of Motion Magnitude")
    hist_ax.set_xlabel("Area-normalized vessel motion")
    hist_ax.set_ylabel("Count")
    hist_fig.tight_layout()

    overlay_images: List[Tuple[str, np.ndarray]] = []
    overlay_video_frames: List[np.ndarray] = []
    for idx, frame in enumerate(color_frames):
        overlay = draw_mask_contours(frame, masks[idx])
        if idx < len(restricted_flows):
            overlay = draw_sparse_flow_arrows(
                overlay,
                restricted_flows[idx],
                step=args.arrow_step,
                scale=args.arrow_scale,
                thickness=args.arrow_thickness,
            )
        overlay_video_frames.append(overlay)
        if idx % args.overlay_stride == 0:
            overlay_images.append((f"overlay_{idx:05d}.png", overlay))

    return {
        "motion_signal_figure": motion_fig,
        "motion_histogram_figure": hist_fig,
        "overlay_images": overlay_images,
        "overlay_video_frames": overlay_video_frames,
    }


def save_outputs(
    output_dir: Path,
    metrics_df: pd.DataFrame,
    framewise_df: pd.DataFrame,
    signal_df: pd.DataFrame,
    smoothed_df: pd.DataFrame,
    visualization_artifacts: Dict[str, object],
    fps: float,
) -> None:
    """Save CSVs, plots, overlay images, and overlay video."""
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = output_dir / "overlay_images"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    metrics_df.to_csv(output_dir / "metrics_summary.csv", index=False)
    framewise_df.to_csv(output_dir / "framewise_features.csv", index=False)
    signal_df.to_csv(output_dir / "motion_signal_raw.csv", index=False)
    smoothed_df.to_csv(output_dir / "motion_signal_smoothed.csv", index=False)

    motion_fig = visualization_artifacts["motion_signal_figure"]
    hist_fig = visualization_artifacts["motion_histogram_figure"]
    motion_fig.savefig(output_dir / "motion_signal_plot.png", dpi=200)
    hist_fig.savefig(output_dir / "motion_histogram.png", dpi=200)
    plt.close(motion_fig)
    plt.close(hist_fig)

    overlay_images = visualization_artifacts["overlay_images"]
    for filename, overlay_frame in overlay_images:
        cv2.imwrite(str(overlay_dir / filename), overlay_frame)

    overlay_video_frames = visualization_artifacts["overlay_video_frames"]
    if not overlay_video_frames:
        raise RuntimeError("No overlay frames were generated for overlay_video.mp4.")

    height, width = overlay_video_frames[0].shape[:2]
    video_writer = cv2.VideoWriter(
        str(output_dir / "overlay_video.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps if fps > 0 else 30.0,
        (width, height),
    )
    if not video_writer.isOpened():
        raise RuntimeError(f"Could not open overlay video for writing: {output_dir / 'overlay_video.mp4'}")

    for overlay_frame in overlay_video_frames:
        video_writer.write(overlay_frame)
    video_writer.release()


def print_summary(metrics_df: pd.DataFrame) -> None:
    """Print summary metrics to stdout."""
    print("\n===== Summary Metrics =====")
    for _, row in metrics_df.iterrows():
        print(f"{row['metric']}: {row['value']}")


def filter_visualization_inputs(
    color_frames: List[np.ndarray],
    masks: List[np.ndarray],
    restricted_flows: List[Dict[str, np.ndarray]],
    framewise_df: pd.DataFrame,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[Dict[str, np.ndarray]]]:
    """Align visualization inputs to the stable temporal window."""
    if "stable_window_mask" not in framewise_df.columns:
        return color_frames, masks, restricted_flows

    stable_window_mask = framewise_df["stable_window_mask"].to_numpy(dtype=bool)
    if stable_window_mask.size != len(restricted_flows):
        return color_frames, masks, restricted_flows

    filtered_color_frames = [color_frames[idx] for idx, keep in enumerate(stable_window_mask) if keep]
    filtered_masks = [masks[idx] for idx, keep in enumerate(stable_window_mask) if keep]
    filtered_restricted_flows = [restricted_flows[idx] for idx, keep in enumerate(stable_window_mask) if keep]

    if not filtered_color_frames or not filtered_masks or not filtered_restricted_flows:
        return color_frames, masks, restricted_flows

    return filtered_color_frames, filtered_masks, filtered_restricted_flows


def main() -> None:
    """Run the full motion-analysis pipeline in the required order."""
    args = parse_args()
    input_video = Path(args.input_video).resolve()
    output_dir = Path(args.output_dir).resolve()

    # Step 1. Load MP4 video
    color_frames, fps = load_video_frames(input_video, args.fps_override)

    # Step 2. Convert frames to grayscale
    gray_frames = convert_frames_to_grayscale(color_frames)

    # Step 3. Preprocess frames
    preprocessed_frames = preprocess_frames(gray_frames, args)

    # Step 4. Run real vessel segmentation on every frame
    raw_masks = segment_vessel_frames(preprocessed_frames, args)

    # Step 5. Post-process masks
    cleaned_masks, mask_stats = post_process_masks(raw_masks, args.min_component_size)

    # Step 6. Compute dense optical flow on the full frame for each pair (t, t+1)
    flows = compute_all_optical_flow(preprocessed_frames, args)

    # Step 7. Restrict optical flow using vessel mask intersection: mask_t AND mask_t+1
    restricted_flows = restrict_all_flows(flows, cleaned_masks)

    # Step 8. Aggregate vessel motion into a scalar signal
    framewise_df = aggregate_motion_features(
        restricted_flows=restricted_flows,
        masks=cleaned_masks,
        mask_stats=mask_stats,
        fps=fps,
        direction_magnitude_threshold=args.direction_magnitude_threshold,
    )
    framewise_df = suppress_motion_outliers(framewise_df)
    framewise_df = apply_stable_temporal_window(framewise_df, args)

    # Step 9. Smooth the temporal signal
    signal_df = build_temporal_signal(framewise_df)
    signal_df = filter_signal_to_stable_window(signal_df, framewise_df)
    smoothed_df = smooth_signal(signal_df, args)
    framewise_df = framewise_df.merge(smoothed_df, on=["frame_index", "time_sec"], how="left")
    framewise_df = framewise_df[
        [
            "frame_index",
            "time_sec",
            "motion_signal_raw",
            "motion_signal_smoothed",
            "mean_dx",
            "mean_dy",
            "directional_consistency",
            "angular_variance",
            "motion_entropy",
            "mask_iou_next",
            "vessel_area",
            "component_count",
            "stable_condition",
            "stable_window_mask",
        ]
    ]

    # Step 10. Compute motion metrics
    metrics_df = compute_metrics(signal_df, smoothed_df, framewise_df, mask_stats, fps, args)

    # Step 11. Generate visualizations
    viz_color_frames, viz_masks, viz_restricted_flows = filter_visualization_inputs(
        color_frames=color_frames,
        masks=cleaned_masks,
        restricted_flows=restricted_flows,
        framewise_df=framewise_df,
    )
    visualization_artifacts = generate_visualizations(
        color_frames=viz_color_frames,
        masks=viz_masks,
        restricted_flows=viz_restricted_flows,
        signal_df=signal_df,
        smoothed_df=smoothed_df,
        args=args,
    )

    # Step 12. Save outputs
    save_outputs(
        output_dir=output_dir,
        metrics_df=metrics_df,
        framewise_df=framewise_df,
        signal_df=signal_df,
        smoothed_df=smoothed_df,
        visualization_artifacts=visualization_artifacts,
        fps=fps,
    )

    print_summary(metrics_df)


if __name__ == "__main__":
    main()
