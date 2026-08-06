#!/usr/bin/env python3
"""Restore one full connected coronary-tree template across an MP4.

Flow:
1) nnU-Net segments every frame.
2) Choose the frame whose largest connected component has the largest area.
3) Register the anchor directly to every frame with bidirectional RAFT.
4) Remove persistent catheter pixels from the canonical full-vessel template.
   Direct anchor-to-frame registration avoids cumulative sequential drift.
5) Export one restored full-tree mask and overlay per frame.

This intentionally does not run Sato, full DeNVeR, NIR, multi-keyframe fusion,
or union the template with noisy per-frame predictions.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence


def _ensure_runtime() -> None:
    """Re-enter a configured Conda environment when dependencies are missing."""
    try:
        import cv2  # noqa: F401
        import nnunetv2  # noqa: F401
        import SimpleITK  # noqa: F401
        import torch  # noqa: F401
        return
    except ModuleNotFoundError as exc:
        if os.environ.get("VESSEL_REEXEC") == "1":
            raise RuntimeError("Inference dependencies remain missing after Conda re-entry") from exc

    conda = shutil.which("conda")
    if conda is None:
        raise RuntimeError("Inference dependencies are missing and Conda was not found")

    listing = subprocess.run(
        [conda, "env", "list", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    installed = {Path(item).name for item in json.loads(listing.stdout).get("envs", [])}
    requested = os.environ.get("DENVER_ENV", "denver")
    selected = next((name for name in (requested, "heart_vessels") if name in installed), None)
    if selected is None:
        raise RuntimeError(f"Neither {requested!r} nor 'heart_vessels' is installed")

    os.environ["VESSEL_REEXEC"] = "1"
    os.execv(
        conda,
        [conda, "run", "--no-capture-output", "-n", selected, "python", str(Path(__file__).resolve()), *sys.argv[1:]],
    )


_ensure_runtime()

import cv2
import numpy as np
import SimpleITK as sitk
import torch

from nnunet_adapter import ModelConfig, build_predict_command, discover_model


ROOT = Path(__file__).resolve().parent
NNUNET_RESULTS = ROOT / "nnUNet_results"
RAFT_ROOT = ROOT / "denver" / "RAFT"
PNG_PATTERN = "[0-9][0-9][0-9][0-9][0-9][0-9].png"
FLOW_TAG = 202021.25


def import_raft(raft_root: Path) -> tuple[Any, Any]:
    core = str((raft_root / "core").resolve())
    sys.path.insert(0, core)
    try:
        from raft import RAFT  # type: ignore
        from utils.utils import InputPadder  # type: ignore
    finally:
        sys.path.remove(core)
    return RAFT, InputPadder


def save_png(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Failed to write PNG: {path}")


def write_flo(path: Path, flow: np.ndarray) -> None:
    temporary = path.with_suffix(".flo.tmp")
    with temporary.open("wb") as handle:
        np.asarray(FLOW_TAG, np.float32).tofile(handle)
        np.asarray(flow.shape[1], np.int32).tofile(handle)
        np.asarray(flow.shape[0], np.int32).tofile(handle)
        np.asarray(flow, np.float32).tofile(handle)
    os.replace(temporary, path)


def read_flo(path: Path, expected_shape: tuple[int, int]) -> np.ndarray:
    with path.open("rb") as handle:
        tag = np.fromfile(handle, np.float32, 1)
        width = np.fromfile(handle, np.int32, 1)
        height = np.fromfile(handle, np.int32, 1)
        data = np.fromfile(handle, np.float32)
    shape = (int(height[0]), int(width[0]))
    if tag.size != 1 or tag[0] != FLOW_TAG or shape != expected_shape or data.size != shape[0] * shape[1] * 2:
        raise ValueError(f"Invalid flow file: {path}")
    return data.reshape(*shape, 2)


class AttrDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input coronary angiography MP4")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--min-component-area", type=int, default=32)
    parser.add_argument("--max-hole-area", type=int, default=64)
    parser.add_argument("--raft-checkpoint", help="Override bundled RAFT checkpoint")
    parser.add_argument("--raft-iterations", type=int, default=20)
    parser.add_argument("--raft-batch-size", type=int, default=4)
    parser.add_argument("--flow-consistency-threshold", type=float, default=2.0)
    parser.add_argument("--minimum-flow-reliability", type=float, default=0.20)
    parser.add_argument("--minimum-area-ratio", type=float, default=0.55)
    parser.add_argument("--maximum-area-ratio", type=float, default=1.60)
    parser.add_argument("--overlay-alpha", type=float, default=0.45)
    parser.add_argument("--disable-tta", action="store_true")
    parser.add_argument("--reuse-cache", action="store_true")
    parser.add_argument("--keep-intermediate", action="store_true")
    args = parser.parse_args()

    if args.min_component_area < 1 or args.max_hole_area < 0:
        parser.error("Invalid component/hole area")
    if args.raft_iterations < 1 or args.raft_batch_size < 1:
        parser.error("RAFT iterations and batch size must be positive")
    if args.flow_consistency_threshold <= 0:
        parser.error("Flow consistency threshold must be positive")
    if not 0 <= args.minimum_flow_reliability <= 1:
        parser.error("Minimum flow reliability must be in [0, 1]")
    if not 0 < args.minimum_area_ratio <= 1:
        parser.error("Minimum area ratio must be in (0, 1]")
    if args.maximum_area_ratio < 1:
        parser.error("Maximum area ratio must be >= 1")
    if not 0 <= args.overlay_alpha <= 1:
        parser.error("Overlay alpha must be in [0, 1]")
    return args


def configure_logging(output: Path) -> logging.Logger:
    output.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("restore_full_component")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (
        logging.FileHandler(output / "pipeline.log", mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def choose_device(requested: Optional[str]) -> str:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    return requested or ("cuda" if torch.cuda.is_available() else "cpu")


def output_directories(output: Path) -> dict[str, Path]:
    names = (
        "raw_nnunet_masks",
        "cleaned_nnunet_masks",
        "largest_components",
        "anchor",
        "flows",
        "restored_masks",
        "overlays",
    )
    directories = {name: output / name for name in names}
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    for direction in ("anchor_to_frame", "frame_to_anchor"):
        (directories["flows"] / direction).mkdir(parents=True, exist_ok=True)
    return directories


def clear_pngs(directory: Path) -> None:
    for path in directory.glob(PNG_PATTERN):
        path.unlink()


def decode_frames(input_path: Path, logger: logging.Logger) -> tuple[list[np.ndarray], float]:
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")
    reported_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame is None or not frame.size:
            raise RuntimeError(f"Empty frame at index {len(frames)}")
        if frames and frame.shape != frames[0].shape:
            raise RuntimeError(f"Frame {len(frames)} changed resolution")
        frames.append(frame)
    capture.release()
    if not frames:
        raise RuntimeError("No frames decoded")
    if reported_count and reported_count != len(frames):
        raise RuntimeError(f"Decoded {len(frames)} frames, container reports {reported_count}")
    logger.info("Decoded %d frames, %dx%d, %.6g FPS", len(frames), frames[0].shape[1], frames[0].shape[0], fps)
    return frames, fps


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    low, high = float(gray.min()), float(gray.max())
    if high > low:
        gray = np.clip((gray.astype(np.float32) - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0, sigmaY=1.0)


def nnunet_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for name in ("nnUNet_raw", "nnUNet_preprocessed"):
        path = ROOT / name
        path.mkdir(parents=True, exist_ok=True)
        environment[name] = str(path.resolve())
    environment["nnUNet_results"] = str(NNUNET_RESULTS.resolve())
    return environment


def run_logged(command: Sequence[str], environment: dict[str, str], logger: logging.Logger, label: str) -> int:
    logger.info("%s command: %s", label, " ".join(command))
    process = subprocess.Popen(
        list(command),
        cwd=str(ROOT),
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        logger.info("[%s] %s", label, line.rstrip())
    return process.wait()


def read_prediction(path: Path, shape: tuple[int, int]) -> np.ndarray:
    prediction = np.squeeze(sitk.GetArrayFromImage(sitk.ReadImage(str(path))))
    if prediction.ndim != 2:
        raise RuntimeError(f"Invalid prediction shape {prediction.shape}: {path}")
    if prediction.shape != shape:
        prediction = cv2.resize(prediction.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return prediction > 0


def validate_binary_sequence(directory: Path, count: int, shape: tuple[int, int]) -> Optional[list[np.ndarray]]:
    paths = sorted(directory.glob(PNG_PATTERN))
    if len(paths) != count:
        return None
    masks: list[np.ndarray] = []
    for index, path in enumerate(paths):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if path.name != f"{index:06d}.png" or image is None or image.ndim != 2 or image.shape != shape:
            return None
        if not set(np.unique(image).tolist()).issubset({0, 255}):
            return None
        masks.append(image > 0)
    return masks


def run_nnunet(
    frames: Sequence[np.ndarray],
    raw_dir: Path,
    output: Path,
    model: ModelConfig,
    device: str,
    args: argparse.Namespace,
    logger: logging.Logger,
) -> tuple[list[np.ndarray], list[int]]:
    shape = frames[0].shape[:2]
    if args.reuse_cache:
        cached = validate_binary_sequence(raw_dir, len(frames), shape)
        if cached is not None:
            logger.info("Reused %d validated nnU-Net masks", len(cached))
            return cached, []

    if shutil.which("nnUNetv2_predict") is None:
        raise RuntimeError("nnUNetv2_predict is unavailable")

    work = output / "nnunet_work"
    if work.exists():
        shutil.rmtree(work)
    input_dir, prediction_dir = work / "input", work / "predictions"
    input_dir.mkdir(parents=True)
    prediction_dir.mkdir(parents=True)

    processed = [preprocess_frame(frame) for frame in frames]
    for index, image in enumerate(processed):
        sitk.WriteImage(
            sitk.GetImageFromArray(image.astype(np.float32)),
            str(input_dir / f"frame_{index:06d}_0000.nii.gz"),
        )

    command = build_predict_command(model, input_dir, prediction_dir, device, args.disable_tta)
    exit_code = run_logged(command, nnunet_environment(), logger, "nnU-Net")
    if exit_code:
        logger.warning("nnU-Net exited with code %d; validating produced predictions", exit_code)

    valid: dict[int, np.ndarray] = {}
    failures: list[int] = []
    for index in range(len(frames)):
        path = prediction_dir / f"frame_{index:06d}.nii.gz"
        if path.is_file():
            try:
                valid[index] = read_prediction(path, shape)
                continue
            except Exception as exc:
                logger.error("Invalid nnU-Net frame %06d: %s", index, exc)
        failures.append(index)

    if not valid:
        raise RuntimeError("nnU-Net produced no valid masks")

    masks: list[np.ndarray] = []
    for index in range(len(frames)):
        if index in valid:
            masks.append(valid[index])
        else:
            nearest = min(valid, key=lambda candidate: (abs(candidate - index), candidate))
            masks.append(valid[nearest].copy())
            logger.warning("nnU-Net fallback: frame %06d uses mask %06d", index, nearest)

    clear_pngs(raw_dir)
    for index, mask in enumerate(masks):
        save_png(raw_dir / f"{index:06d}.png", mask.astype(np.uint8) * 255)
    if not args.keep_intermediate:
        shutil.rmtree(work)
    return masks, failures


def remove_tiny_components(mask: np.ndarray, minimum_area: int) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    result = np.zeros(mask.shape, dtype=bool)
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= minimum_area:
            result[labels == label] = True
    return result


def fill_small_holes(mask: np.ndarray, maximum_area: int) -> np.ndarray:
    if maximum_area <= 0:
        return mask.copy()
    inverse = (~mask).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(inverse, 8)
    result = mask.copy()
    height, width = mask.shape
    for label in range(1, count):
        x, y, box_width, box_height, area = (int(value) for value in stats[label])
        touches_edge = x == 0 or y == 0 or x + box_width == width or y + box_height == height
        if not touches_edge and area <= maximum_area:
            result[labels == label] = True
    return result


def largest_component(mask: np.ndarray) -> tuple[np.ndarray, int]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if count <= 1:
        return np.zeros(mask.shape, dtype=bool), 0
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[label, cv2.CC_STAT_AREA])
    return labels == label, area


def clean_and_extract_components(
    raw_masks: Sequence[np.ndarray],
    cleaned_dir: Path,
    component_dir: Path,
    args: argparse.Namespace,
    logger: logging.Logger,
) -> tuple[list[np.ndarray], list[np.ndarray], list[int]]:
    clear_pngs(cleaned_dir)
    clear_pngs(component_dir)
    cleaned: list[np.ndarray] = []
    largest: list[np.ndarray] = []
    areas: list[int] = []
    for index, raw in enumerate(raw_masks):
        mask = fill_small_holes(remove_tiny_components(raw, args.min_component_area), args.max_hole_area)
        component, area = largest_component(mask)
        cleaned.append(mask)
        largest.append(component)
        areas.append(area)
        save_png(cleaned_dir / f"{index:06d}.png", mask.astype(np.uint8) * 255)
        save_png(component_dir / f"{index:06d}.png", component.astype(np.uint8) * 255)
    logger.info("Extracted largest component for %d frames", len(raw_masks))
    return cleaned, largest, areas


def select_anchor(
    frames: Sequence[np.ndarray],
    cleaned_masks: Sequence[np.ndarray],
    largest_masks: Sequence[np.ndarray],
    areas: Sequence[int],
    anchor_dir: Path,
    logger: logging.Logger,
) -> int:
    if not areas or max(areas) <= 0:
        raise RuntimeError("No non-empty connected vessel component was found")
    anchor = max(range(len(areas)), key=lambda index: (areas[index], -index))
    for path in anchor_dir.iterdir():
        if path.is_file():
            path.unlink()
    save_png(anchor_dir / "anchor_frame.png", frames[anchor])
    save_png(anchor_dir / "anchor_cleaned_mask.png", cleaned_masks[anchor].astype(np.uint8) * 255)
    save_png(anchor_dir / "selected_largest_component.png", largest_masks[anchor].astype(np.uint8) * 255)
    write_json(
        anchor_dir / "anchor.json",
        {
            "anchor_frame_index": anchor,
            "largest_component_area_pixels": int(areas[anchor]),
            "selection_rule": "maximum largest-connected-component area across per-frame nnU-Net masks",
        },
    )
    logger.info("Anchor frame: %d, largest component area: %d pixels", anchor, areas[anchor])
    return anchor


def resolve_raft_checkpoint(override: Optional[str]) -> Path:
    checkpoint = Path(override).expanduser() if override else RAFT_ROOT / "models" / "raft-things.pth"
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"RAFT checkpoint not found: {checkpoint}")
    return checkpoint


def direct_flow_path(flows_dir: Path, direction: str, index: int) -> Path:
    return flows_dir / direction / f"{index:06d}.flo"


def validate_direct_flow_cache(flows_dir: Path, count: int, shape: tuple[int, int]) -> bool:
    expected_size = 12 + shape[0] * shape[1] * 2 * 4
    for direction in ("anchor_to_frame", "frame_to_anchor"):
        paths = sorted((flows_dir / direction).glob("*.flo"))
        if len(paths) != count:
            return False
        for index, path in enumerate(paths):
            if path.name != f"{index:06d}.flo" or path.stat().st_size != expected_size:
                return False
    return True


def run_direct_raft(
    frames: Sequence[np.ndarray],
    anchor_index: int,
    flows_dir: Path,
    checkpoint: Path,
    device_name: str,
    args: argparse.Namespace,
    logger: logging.Logger,
) -> None:
    count, shape = len(frames), frames[0].shape[:2]
    if args.reuse_cache and validate_direct_flow_cache(flows_dir, count, shape):
        logger.info("Reused %d direct anchor/frame flow pairs", count)
        return

    for direction in ("anchor_to_frame", "frame_to_anchor"):
        for path in (flows_dir / direction).glob("*.flo"):
            path.unlink()

    RAFT, InputPadder = import_raft(RAFT_ROOT)
    raft_args = AttrDict(
        small="small" in checkpoint.name,
        mixed_precision=False,
        alternate_corr=False,
        dropout=0.0,
    )
    model = RAFT(raft_args)
    state = torch.load(str(checkpoint), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()}, strict=True)
    device = torch.device(device_name)
    model.to(device).eval()

    zero = np.zeros((*shape, 2), dtype=np.float32)
    write_flo(direct_flow_path(flows_dir, "anchor_to_frame", anchor_index), zero)
    write_flo(direct_flow_path(flows_dir, "frame_to_anchor", anchor_index), zero)

    indices_all = [index for index in range(count) if index != anchor_index]
    anchor_rgb = cv2.cvtColor(frames[anchor_index], cv2.COLOR_BGR2RGB)
    logger.info("RAFT: direct anchor registration for %d target frames", len(indices_all))

    with torch.no_grad():
        for offset in range(0, len(indices_all), args.raft_batch_size):
            indices = indices_all[offset:offset + args.raft_batch_size]
            anchor_batch = torch.stack(
                [torch.from_numpy(anchor_rgb).permute(2, 0, 1) for _ in indices]
            ).float().to(device)
            target_batch = torch.stack(
                [
                    torch.from_numpy(cv2.cvtColor(frames[index], cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
                    for index in indices
                ]
            ).float().to(device)
            padder = InputPadder(anchor_batch.shape)
            anchor_pad, target_pad = padder.pad(anchor_batch, target_batch)
            _, anchor_to_frame = model(anchor_pad, target_pad, iters=args.raft_iterations, test_mode=True)
            _, frame_to_anchor = model(target_pad, anchor_pad, iters=args.raft_iterations, test_mode=True)
            anchor_to_frame = padder.unpad(anchor_to_frame).permute(0, 2, 3, 1).cpu().numpy()
            frame_to_anchor = padder.unpad(frame_to_anchor).permute(0, 2, 3, 1).cpu().numpy()
            for local, index in enumerate(indices):
                if not np.isfinite(anchor_to_frame[local]).all() or not np.isfinite(frame_to_anchor[local]).all():
                    raise RuntimeError(f"Non-finite RAFT flow for frame {index}")
                write_flo(direct_flow_path(flows_dir, "anchor_to_frame", index), anchor_to_frame[local])
                write_flo(direct_flow_path(flows_dir, "frame_to_anchor", index), frame_to_anchor[local])
            logger.info("RAFT: completed %d/%d target frames", min(offset + len(indices), len(indices_all)), len(indices_all))

    del model
    if device_name == "cuda":
        torch.cuda.empty_cache()
    if not validate_direct_flow_cache(flows_dir, count, shape):
        raise RuntimeError("Direct RAFT cache validation failed")


def remap_with_flow(image: np.ndarray, target_to_source: np.ndarray, interpolation: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = image.shape
    xx, yy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    map_x = xx + target_to_source[..., 0]
    map_y = yy + target_to_source[..., 1]
    warped = cv2.remap(
        image.astype(np.float32),
        map_x,
        map_y,
        interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped, map_x, map_y


def refine_canonical_mask(
    selected_mask: np.ndarray,
    observed_components: Sequence[np.ndarray],
    areas: Sequence[int],
    anchor_index: int,
    flows_dir: Path,
    anchor_dir: Path,
    logger: logging.Logger,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Remove only persistent, elongated top-border foreground (the catheter)."""
    selected_area = int(selected_mask.sum())
    weak = [
        index for index, area in enumerate(areas)
        if index != anchor_index and area <= 0.25 * selected_area
    ]
    if len(weak) > 64:
        weak = [weak[index] for index in np.linspace(0, len(weak) - 1, 64, dtype=int)]

    votes = np.zeros(selected_mask.shape, np.float32)
    for index in weak:
        anchor_to_frame = read_flo(
            direct_flow_path(flows_dir, "anchor_to_frame", index),
            selected_mask.shape,
        )
        mapped, _, _ = remap_with_flow(
            observed_components[index].astype(np.float32),
            anchor_to_frame,
            cv2.INTER_LINEAR,
        )
        votes += mapped >= 0.50

    artifact = np.zeros_like(selected_mask)
    if weak:
        persistent = (votes / len(weak) >= 0.15) & selected_mask
        count, labels, stats, _ = cv2.connectedComponentsWithStats(persistent.astype(np.uint8), 8)
        height = selected_mask.shape[0]
        for label in range(1, count):
            _, y, _, box_height, area = (int(value) for value in stats[label])
            if y <= 0.03 * height and box_height >= 0.12 * height and area >= 64:
                artifact[labels == label] = True

    refined, refined_area = largest_component(selected_mask & ~artifact)
    applied = bool(artifact.any() and refined_area >= 0.70 * selected_area)
    canonical = refined if applied else selected_mask.copy()
    if not applied:
        artifact.fill(False)

    save_png(anchor_dir / "persistent_catheter_mask.png", artifact.astype(np.uint8) * 255)
    save_png(anchor_dir / "canonical_vessel_component.png", canonical.astype(np.uint8) * 255)
    info = {
        "weak_frame_count": len(weak),
        "persistent_vote_threshold": 0.15,
        "catheter_removal_applied": applied,
        "removed_pixels": int(artifact.sum()),
        "canonical_area_pixels": int(canonical.sum()),
    }
    write_json(
        anchor_dir / "anchor.json",
        {
            "anchor_frame_index": anchor_index,
            "selected_component_area_pixels": selected_area,
            "selection_rule": "maximum largest-connected-component area across per-frame nnU-Net masks",
            "canonical_refinement": info,
        },
    )
    logger.info(
        "Canonical refinement: catheter=%s, removed=%d, final_area=%d",
        applied,
        int(artifact.sum()),
        int(canonical.sum()),
    )
    return canonical, info


def flow_consistency(
    frame_to_anchor: np.ndarray,
    anchor_to_frame: np.ndarray,
    threshold: float,
) -> np.ndarray:
    _, map_x, map_y = remap_with_flow(
        np.zeros(frame_to_anchor.shape[:2], np.float32),
        frame_to_anchor,
        cv2.INTER_NEAREST,
    )
    sampled_x = cv2.remap(
        anchor_to_frame[..., 0], map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    sampled_y = cv2.remap(
        anchor_to_frame[..., 1], map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    error = np.hypot(frame_to_anchor[..., 0] + sampled_x, frame_to_anchor[..., 1] + sampled_y)
    magnitude = np.hypot(frame_to_anchor[..., 0], frame_to_anchor[..., 1]) + np.hypot(sampled_x, sampled_y)
    height, width = frame_to_anchor.shape[:2]
    in_bounds = (map_x >= 0) & (map_x <= width - 1) & (map_y >= 0) & (map_y <= height - 1)
    return in_bounds & (error <= threshold + 0.01 * magnitude)


def component_geometry(mask: np.ndarray) -> Optional[tuple[np.ndarray, float, float]]:
    yy, xx = np.nonzero(mask)
    if len(xx) < 3:
        return None
    points = np.column_stack((xx, yy)).astype(np.float64)
    center = points.mean(axis=0)
    centered = points - center
    covariance = centered.T @ centered / max(1, len(points) - 1)
    values, vectors = np.linalg.eigh(covariance)
    axis = vectors[:, int(np.argmax(values))]
    angle = float(np.arctan2(axis[1], axis[0]))
    scale_proxy = float(np.sqrt(max(values.max(), 1e-8)))
    return center, angle, scale_proxy


def similarity_fallback(anchor_mask: np.ndarray, observed_component: np.ndarray) -> np.ndarray:
    """Shape-preserving fallback using current-frame component only for pose."""
    anchor_geometry = component_geometry(anchor_mask)
    target_geometry = component_geometry(observed_component)
    if anchor_geometry is None or target_geometry is None:
        return anchor_mask.copy()

    anchor_center, anchor_angle, anchor_scale = anchor_geometry
    target_center, target_angle, target_scale = target_geometry
    angle = target_angle - anchor_angle
    while angle > np.pi / 2:
        angle -= np.pi
    while angle < -np.pi / 2:
        angle += np.pi
    scale = float(np.clip(target_scale / max(anchor_scale, 1e-8), 0.75, 1.25))
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = scale * np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    translation = target_center - rotation @ anchor_center
    matrix = np.column_stack((rotation, translation)).astype(np.float32)
    warped = cv2.warpAffine(
        anchor_mask.astype(np.uint8),
        matrix,
        (anchor_mask.shape[1], anchor_mask.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped > 0


def preserve_single_tree(mask: np.ndarray) -> np.ndarray:
    """Close tiny warp gaps, then retain the single connected vessel tree."""
    binary = mask.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    component, _ = largest_component(binary > 0)
    return component


def restore_all_frames(
    canonical_mask: np.ndarray,
    observed_components: Sequence[np.ndarray],
    anchor_index: int,
    flows_dir: Path,
    output_dir: Path,
    args: argparse.Namespace,
    logger: logging.Logger,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    clear_pngs(output_dir)
    shape = canonical_mask.shape
    anchor_area = int(canonical_mask.sum())
    restored: list[np.ndarray] = []
    details: list[dict[str, Any]] = []

    for index in range(len(observed_components)):
        if index == anchor_index:
            mask = canonical_mask.copy()
            detail = {
                "frame_index": index,
                "method": "canonical_anchor",
                "flow_reliability": 1.0,
                "area_ratio": 1.0,
            }
        else:
            anchor_to_frame = read_flo(direct_flow_path(flows_dir, "anchor_to_frame", index), shape)
            frame_to_anchor = read_flo(direct_flow_path(flows_dir, "frame_to_anchor", index), shape)
            soft, _, _ = remap_with_flow(canonical_mask.astype(np.float32), frame_to_anchor, cv2.INTER_LINEAR)
            candidate = preserve_single_tree(soft >= 0.50)
            consistent = flow_consistency(frame_to_anchor, anchor_to_frame, args.flow_consistency_threshold)
            reliability = float(consistent[candidate].mean()) if candidate.any() else 0.0
            area_ratio = float(candidate.sum() / max(1, anchor_area))
            plausible_area = bool(
                candidate.any()
                and args.minimum_area_ratio <= area_ratio <= args.maximum_area_ratio
            )
            if plausible_area and reliability >= args.minimum_flow_reliability:
                mask = candidate
                method = "direct_anchor_to_frame_raft"
            else:
                observed_ratio = float(observed_components[index].sum() / max(1, anchor_area))
                similarity = preserve_single_tree(similarity_fallback(canonical_mask, observed_components[index]))
                similarity_ratio = float(similarity.sum() / max(1, anchor_area))
                similarity_valid = bool(
                    observed_ratio >= 0.35
                    and args.minimum_area_ratio <= similarity_ratio <= args.maximum_area_ratio
                )
                if similarity_valid:
                    mask = similarity
                    method = "shape_preserving_similarity_fallback"
                elif plausible_area:
                    mask = candidate
                    method = "low_reliability_direct_raft_fallback"
                else:
                    mask = candidate if candidate.any() else canonical_mask.copy()
                    method = "last_resort_template"
            detail = {
                "frame_index": index,
                "method": method,
                "flow_reliability": reliability,
                "raft_area_ratio": area_ratio,
                "final_area_ratio": float(mask.sum() / max(1, anchor_area)),
                "observed_component_area": int(observed_components[index].sum()),
            }

        restored.append(mask)
        details.append(detail)
        save_png(output_dir / f"{index:06d}.png", mask.astype(np.uint8) * 255)

    logger.info(
        "Restoration: %d masks; %d reliable RAFT, %d low-reliability RAFT, %d similarity",
        len(restored),
        sum(item["method"] == "direct_anchor_to_frame_raft" for item in details),
        sum(item["method"] == "low_reliability_direct_raft_fallback" for item in details),
        sum(item["method"] == "shape_preserving_similarity_fallback" for item in details),
    )
    return restored, details


def color_overlay(frame: np.ndarray, mask: np.ndarray, alpha: float) -> np.ndarray:
    result = frame.copy()
    region = mask.astype(bool)
    tint = np.zeros_like(frame)
    tint[:] = (0, 255, 0)
    result[region] = cv2.addWeighted(frame[region], 1.0 - alpha, tint[region], alpha, 0)
    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, (0, 255, 255), 1)
    return result


def write_outputs(
    frames: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    overlays_dir: Path,
    video_path: Path,
    fps: float,
    alpha: float,
) -> None:
    clear_pngs(overlays_dir)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {video_path}")
    try:
        for index, (frame, mask) in enumerate(zip(frames, masks)):
            overlay = color_overlay(frame, mask, alpha)
            save_png(overlays_dir / f"{index:06d}.png", overlay)
            writer.write(overlay)
    finally:
        writer.release()

    capture = cv2.VideoCapture(str(video_path))
    opened = capture.isOpened()
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if opened else 0
    capture.release()
    if not opened or count != len(frames):
        raise RuntimeError(f"Overlay video validation failed: {count}/{len(frames)} frames")


def validate_restored_masks(directory: Path, count: int, shape: tuple[int, int]) -> None:
    masks = validate_binary_sequence(directory, count, shape)
    if masks is None:
        raise RuntimeError("Restored-mask validation failed")
    for index, mask in enumerate(masks):
        component, area = largest_component(mask)
        if area <= 0 or not np.array_equal(component, mask):
            raise RuntimeError(f"Restored frame {index} is not one non-empty connected component")


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    logger = configure_logging(output)
    started = time.perf_counter()
    summary: dict[str, Any] = {
        "status": "failed",
        "input": str(input_path),
        "output": str(output),
        "method": "per-frame nnU-Net; maximum largest-component anchor; direct anchor-to-frame RAFT template restoration",
        "sato_used": False,
        "full_denver_used": False,
        "sequential_mask_propagation_used": False,
        "per_frame_mask_union_used": False,
    }

    try:
        if not input_path.is_file():
            raise FileNotFoundError(f"Input not found: {input_path}")
        device = choose_device(args.device)
        directories = output_directories(output)
        model = discover_model(NNUNET_RESULTS)
        checkpoint = resolve_raft_checkpoint(args.raft_checkpoint)

        frames, fps = decode_frames(input_path, logger)
        frame_count, shape = len(frames), frames[0].shape[:2]
        raw_masks, nnunet_failures = run_nnunet(frames, directories["raw_nnunet_masks"], output, model, device, args, logger)
        cleaned_masks, largest_masks, areas = clean_and_extract_components(
            raw_masks,
            directories["cleaned_nnunet_masks"],
            directories["largest_components"],
            args,
            logger,
        )
        anchor_index = select_anchor(
            frames,
            cleaned_masks,
            largest_masks,
            areas,
            directories["anchor"],
            logger,
        )
        selected_mask = largest_masks[anchor_index]

        run_direct_raft(
            frames,
            anchor_index,
            directories["flows"],
            checkpoint,
            device,
            args,
            logger,
        )
        canonical_mask, canonical_refinement = refine_canonical_mask(
            selected_mask,
            largest_masks,
            areas,
            anchor_index,
            directories["flows"],
            directories["anchor"],
            logger,
        )
        restored_masks, restoration_details = restore_all_frames(
            canonical_mask,
            largest_masks,
            anchor_index,
            directories["flows"],
            directories["restored_masks"],
            args,
            logger,
        )

        overlay_path = output / "overlay.mp4"
        write_outputs(frames, restored_masks, directories["overlays"], overlay_path, fps, args.overlay_alpha)
        validate_restored_masks(directories["restored_masks"], frame_count, shape)

        method_counts = {
            method: sum(item["method"] == method for item in restoration_details)
            for method in sorted({item["method"] for item in restoration_details})
        }
        summary.update(
            status="success",
            device=device,
            input_frame_count=frame_count,
            final_mask_count=len(restored_masks),
            input_fps=fps,
            input_resolution={"width": shape[1], "height": shape[0]},
            anchor_frame_index=anchor_index,
            canonical_component_area_pixels=int(canonical_mask.sum()),
            canonical_refinement=canonical_refinement,
            nnunet={
                "dataset": model.dataset,
                "trainer": model.trainer,
                "plans": model.plans,
                "configuration": model.configuration,
                "folds": list(model.folds),
                "checkpoint_name": model.checkpoint_name,
                "checkpoint_paths": [str(path) for path in model.checkpoint_paths],
                "fallback_frames": nnunet_failures,
            },
            raft={
                "checkpoint": str(checkpoint),
                "registration": "direct anchor-to-each-frame bidirectional flow",
                "iterations": args.raft_iterations,
            },
            restoration={
                "method_counts": method_counts,
                "fallback_frame_count": frame_count - method_counts.get("direct_anchor_to_frame_raft", 0) - 1,
            },
            overlay_path=str(overlay_path),
            total_runtime_seconds=round(time.perf_counter() - started, 3),
        )
        write_json(output / "restoration_details.json", {"frames": restoration_details})
        write_json(output / "summary.json", summary)
        logger.info(
            "SUCCESS | frames=%d | anchor=%d | canonical_area=%d | runtime=%.3fs",
            frame_count,
            anchor_index,
            int(canonical_mask.sum()),
            summary["total_runtime_seconds"],
        )
        return 0
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["total_runtime_seconds"] = round(time.perf_counter() - started, 3)
        write_json(output / "summary.json", summary)
        logger.exception("Pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
