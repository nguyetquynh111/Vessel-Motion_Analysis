"""Automatic discovery and command construction for a bundled nnU-Net model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    dataset: str
    trainer: str
    plans: str
    configuration: str
    folds: tuple[str, ...]
    checkpoint_name: str
    model_dir: Path
    checkpoint_paths: tuple[Path, ...]


def discover_model(results_root: Path) -> ModelConfig:
    preferred = results_root / "Dataset001_Coronary"
    dataset_dirs = [preferred] if preferred.is_dir() else sorted(results_root.glob("Dataset*"))
    candidates: list[ModelConfig] = []
    for dataset_dir in dataset_dirs:
        if not dataset_dir.is_dir():
            continue
        for model_dir in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
            parts = model_dir.name.split("__")
            if len(parts) != 3 or not (model_dir / "plans.json").is_file() or not (model_dir / "dataset.json").is_file():
                continue
            fold_dirs = sorted(path for path in model_dir.glob("fold_*") if path.is_dir())
            checkpoint = next(
                (name for name in ("checkpoint_best.pth", "checkpoint_final.pth") if fold_dirs and all((fold / name).is_file() for fold in fold_dirs)),
                None,
            )
            if checkpoint is None:
                continue
            candidates.append(
                ModelConfig(
                    dataset=dataset_dir.name,
                    trainer=parts[0],
                    plans=parts[1],
                    configuration=parts[2],
                    folds=tuple(path.name.removeprefix("fold_") for path in fold_dirs),
                    checkpoint_name=checkpoint,
                    model_dir=model_dir.resolve(),
                    checkpoint_paths=tuple((path / checkpoint).resolve() for path in fold_dirs),
                )
            )
    if not candidates:
        raise FileNotFoundError(f"No complete nnU-Net model was found under {results_root}")
    if len(candidates) != 1:
        raise RuntimeError("Multiple nnU-Net models were found; selection is ambiguous:\n" + "\n".join(str(item.model_dir) for item in candidates))
    return candidates[0]


def build_predict_command(
    model: ModelConfig,
    input_dir: Path,
    prediction_dir: Path,
    device: str,
    disable_tta: bool,
    save_probabilities: bool = False,
) -> list[str]:
    command = [
        "nnUNetv2_predict", "-i", str(input_dir), "-o", str(prediction_dir),
        "-d", model.dataset, "-c", model.configuration, "-f", *model.folds,
        "-tr", model.trainer, "-p", model.plans, "-chk", model.checkpoint_name,
        "-npp", "1", "-nps", "1", "-device", device, "--disable_progress_bar",
    ]
    if disable_tta:
        command.append("--disable_tta")
    if save_probabilities:
        command.append("--save_probabilities")
    return command
