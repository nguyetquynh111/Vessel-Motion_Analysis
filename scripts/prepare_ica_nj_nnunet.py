#!/usr/bin/env python3
"""Convert ICA_NJ_BinarySeg (ICA_PNG + label) into nnU-Net v2 Dataset001_Coronary.

Images go through nnunet_adapter.preprocess.preprocess_frame, the same transform
infer_restore_full_component.py applies to video frames, and are written as
single-channel .nii.gz so training and inference share one reader and one
intensity distribution.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nnunet_adapter.preprocess import preprocess_frame  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "ICA_NJ_BinarySeg" / "V1.0")
    parser.add_argument("--nnunet-raw", type=Path, default=ROOT / "nnUNet_raw")
    parser.add_argument("--dataset-name", default="Dataset001_Coronary")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--write-splits",
        type=Path,
        metavar="PREPROCESSED_DATASET_DIR",
        help="Only write a patient-grouped 5-fold splits_final.json into this directory and exit",
    )
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args()


def patient_id(source_name: str) -> str:
    """nj_86_RCA_LAO.png and nj_86_2_LCA_RAO.png both belong to patient nj_86."""
    parts = Path(source_name).stem.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else parts[0]


def write_patient_splits(dataset_dir: Path, preprocessed_dir: Path, folds: int) -> None:
    cases = json.loads((dataset_dir / "case_mapping.json").read_text())
    by_patient: dict[str, list[str]] = {}
    for case in cases:
        by_patient.setdefault(patient_id(str(case["source"])), []).append(str(case["case_id"]))
    patients = sorted(by_patient)
    np.random.default_rng(12345).shuffle(patients)
    buckets: list[list[str]] = [[] for _ in range(folds)]
    for patient in sorted(patients, key=lambda name: -len(by_patient[name])):
        min(buckets, key=len).extend(by_patient[patient])
    all_cases = sorted(str(case["case_id"]) for case in cases)
    splits = [
        {"train": sorted(set(all_cases) - set(bucket)), "val": sorted(bucket)}
        for bucket in buckets
    ]
    preprocessed_dir.mkdir(parents=True, exist_ok=True)
    (preprocessed_dir / "splits_final.json").write_text(json.dumps(splits, indent=2) + "\n")
    print(
        f"Wrote {folds}-fold patient-grouped splits for {len(patients)} patients: "
        + ", ".join(f"fold {i}: {len(s['train'])}/{len(s['val'])}" for i, s in enumerate(splits))
    )


def write_nifti(array: np.ndarray, path: Path) -> None:
    sitk.WriteImage(sitk.GetImageFromArray(array), str(path), useCompression=True)


def main() -> int:
    args = parse_args()
    if args.write_splits:
        write_patient_splits(args.nnunet_raw / args.dataset_name, args.write_splits, args.folds)
        return 0
    image_dir, label_dir = args.source / "ICA_PNG", args.source / "label"
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Expected {image_dir} and {label_dir}")

    dataset_dir = args.nnunet_raw / args.dataset_name
    images_tr, labels_tr = dataset_dir / "imagesTr", dataset_dir / "labelsTr"
    if (dataset_dir / "dataset.json").is_file() and not args.overwrite:
        count = len(list(labels_tr.glob("*.nii.gz")))
        print(f"{dataset_dir} already exists with {count} cases; pass --overwrite to rebuild")
        return 0
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)
    for stale in (*images_tr.glob("*.nii.gz"), *labels_tr.glob("*.nii.gz")):
        stale.unlink()

    image_paths = sorted(image_dir.glob("*.png"))
    missing = [path.name for path in image_paths if not (label_dir / path.name).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images have no label, e.g. {missing[:5]}")

    cases: list[dict[str, object]] = []
    for index, image_path in enumerate(image_paths):
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        label = cv2.imread(str(label_dir / image_path.name), cv2.IMREAD_GRAYSCALE)
        if image is None or label is None:
            raise RuntimeError(f"Unreadable pair: {image_path.name}")
        if image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        processed = preprocess_frame(image)
        if label.shape != processed.shape:
            label = cv2.resize(label, (processed.shape[1], processed.shape[0]), interpolation=cv2.INTER_NEAREST)
        binary = (label > 127 if label.max() > 1 else label > 0).astype(np.uint8)

        case_id = f"coronary_{index:04d}"
        write_nifti(processed.astype(np.float32), images_tr / f"{case_id}_0000.nii.gz")
        write_nifti(binary, labels_tr / f"{case_id}.nii.gz")
        cases.append({
            "case_id": case_id,
            "source": image_path.name,
            "shape": list(processed.shape),
            "vessel_fraction": round(float(binary.mean()), 5),
        })

    if not cases:
        raise RuntimeError(f"No PNG images in {image_dir}")
    empty = [case["source"] for case in cases if case["vessel_fraction"] == 0]
    if empty:
        print(f"WARNING: {len(empty)} labels are empty, e.g. {empty[:5]}")

    (dataset_dir / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "angiography"},
        "labels": {"background": 0, "vessel": 1},
        "numTraining": len(cases),
        "file_ending": ".nii.gz",
        "name": args.dataset_name,
        "description": "ICA_NJ_BinarySeg V1.0, CLAHE-preprocessed to match video inference",
    }, indent=2) + "\n")
    (dataset_dir / "case_mapping.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Wrote {len(cases)} cases to {dataset_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
