#!/usr/bin/env python3
"""Generate subject-level WBP metrics from retained nnU-Net predictions."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import importlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


MISSING_NIBABEL: ModuleNotFoundError | None = None
MISSING_SURFACE_DISTANCE: ModuleNotFoundError | None = None
nib: Any = None
compute_surface_distances: Any = None
compute_surface_dice_at_tolerance: Any = None

try:
    nib = importlib.import_module("nibabel")
except ModuleNotFoundError as exc:
    MISSING_NIBABEL = exc

try:
    surface_distance: Any = importlib.import_module("surface_distance")
    compute_surface_distances = surface_distance.compute_surface_distances
    compute_surface_dice_at_tolerance = surface_distance.compute_surface_dice_at_tolerance
except ModuleNotFoundError as exc:
    MISSING_SURFACE_DISTANCE = exc


DATASETS = {
    "2154": "Dataset2154_mind_remap",
    "3062": "Dataset3062_mindaomic_remap",
    "3072": "Dataset3072_mindixi_remap",
}

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NNUNET_ROOT = Path("/mnt/g/model_and_data_backup/nnunet/nnunet_data")
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs"

TRAIN_LABELS = {
    "Dataset2154_mind_remap": "MB59",
    "Dataset3062_mindaomic_remap": "AOMIC",
    "Dataset3072_mindixi_remap": "IXI",
}

TEST_LABELS = {
    "Dataset2154_mind_remap": "MB42",
    "Dataset3062_mindaomic_remap": "AOMIC",
    "Dataset3072_mindixi_remap": "IXI",
}

TRAINER_ORDER = [
    "nnUNetTrainerBaselineLossNoMirroring",
    "nnUNetTrainerTreeWeightedCE_plus_DiceLoss_6LevelHierarchy_NoMirroring",
    "nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring",
]

KNOWN_TRAINER_ORDER = TRAINER_ORDER

METHOD_LABELS = {
    "nnUNetTrainerBaselineLossNoMirroring": "L_seg",
    "nnUNetTrainerTreeWeightedCE_plus_DiceLoss_6LevelHierarchy_NoMirroring": "L_twce+seg",
    "nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring": "L_wass+seg",
}

PLAN_SUFFIX = "__nnUNetPlans__3d_fullres"

SMALL_CLASS_NAMES = [
    "5th-Ventricle",
    "non-WM-hypointensities",
    "Right-vessel",
    "Left-vessel",
    "Left-Inf-Lat-Vent",
    "Optic-Chiasm",
    "Right-Inf-Lat-Vent",
    "CC_Mid_Posterior",
    "CC_Central",
    "CC_Mid_Anterior",
]

ORIGINAL_EVALUATOR_SPACING = [1.5, 1.5, 1.5]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nnunet-root", default=str(DEFAULT_NNUNET_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--nsd-tolerance", type=float, default=3.0, help="NSD surface tolerance in millimetres.")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def require_metric_dependencies() -> None:
    if MISSING_NIBABEL is not None:
        raise ModuleNotFoundError(
            f"missing Python dependency for subject metric generation: {MISSING_NIBABEL.name}. "
            "Run this script inside the nnU-Net environment."
        ) from MISSING_NIBABEL
    if MISSING_SURFACE_DISTANCE is not None:
        raise ModuleNotFoundError(
            "missing Python dependency for original NSD evaluation: surface-distance. "
            "Install it with `pip install surface-distance`."
        ) from MISSING_SURFACE_DISTANCE


def read_score_file(path: Path) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            class_name, metric, score = line.split(" ")
            rows.append({"class_name": class_name, "metric": metric.rstrip(":"), "score": float(score)})
    return rows


def mean_score(rows: list[dict[str, float | str]], metric: str, class_names: set[str] | None = None) -> float:
    values = [
        float(row["score"])
        for row in rows
        if row["metric"] == metric and (class_names is None or row["class_name"] in class_names)
    ]
    if not values:
        return float("nan")
    return float(np.mean(values) * 100.0)


def case_id(path: Path) -> str:
    if path.name.endswith(".nii.gz"):
        return path.name.removesuffix(".nii.gz")
    return path.stem


def label_mapping(dataset_json_path: Path) -> dict[str, int]:
    labels = load_json(dataset_json_path)["labels"]
    return {name: int(value) for name, value in labels.items()}


def load_segmentation(path: Path) -> tuple[np.ndarray, tuple[float, ...]]:
    image = nib.load(str(path))
    data = image.get_fdata()
    spacing = tuple(float(value) for value in image.header.get_zooms()[: data.ndim])
    return data, spacing


def dice_score(reference: np.ndarray, prediction: np.ndarray, label: int) -> float:
    ref_mask = reference == label
    pred_mask = prediction == label
    if not ref_mask.any():
        return float("nan")
    if not pred_mask.any():
        return 0.0
    intersection = float(np.sum(ref_mask * pred_mask))
    denominator = float(np.sum(ref_mask) + np.sum(pred_mask))
    return float((2 * intersection) / (denominator + 1e-6))


def normalised_surface_dice(reference: np.ndarray, prediction: np.ndarray, label: int, tolerance: float) -> float:
    ref_mask = reference == label
    pred_mask = prediction == label
    if not ref_mask.any():
        return float("nan")
    if not pred_mask.any():
        return 0.0
    surface_distances = compute_surface_distances(ref_mask, pred_mask, ORIGINAL_EVALUATOR_SPACING)
    return float(compute_surface_dice_at_tolerance(surface_distances, tolerance))


def nanmean(values: list[float]) -> float:
    valid = [value for value in values if not math.isnan(value)]
    if not valid:
        return float("nan")
    return float(np.mean(valid))


def csv_value(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return f"{value:.10g}"


def find_score_file(nnunet_results: Path, test_dataset: str, trainer: str, train_id: str) -> Path:
    score_path = nnunet_results / test_dataset / f"{trainer}{PLAN_SUFFIX}" / f"score_{train_id}.txt"
    if not score_path.exists():
        raise FileNotFoundError(f"missing aggregate score file: {score_path}")
    return score_path


def output_paths(output_dir: Path, seed_label: str) -> tuple[Path, Path, Path]:
    if seed_label == "single":
        suffix = ""
    else:
        suffix = f"_seed_{seed_label}"
    return (
        output_dir / f"wbp_subject_metrics{suffix}.csv",
        output_dir / f"wbp_subject_class_metrics{suffix}.csv",
        output_dir / f"wbp_subject_metric_validation{suffix}.csv",
    )


def prediction_dir(dataset_dir: Path, train_id: str, trainer: str) -> Path:
    return dataset_dir / f"labelsTs_predicted_{train_id}" / trainer


def validate_case_sets(label_dir: Path, prediction_dir: Path, max_cases: int | None = None) -> list[str]:
    cases = [case_id(path) for path in sorted(label_dir.glob("*.nii.gz"))]
    return cases[:max_cases] if max_cases is not None else cases


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def compute_subject_metric_rows(
    subject_id: str,
    label_path: Path,
    prediction_path: Path,
    labels: dict[str, int],
    small_classes: set[str],
    tolerance: float,
) -> tuple[list[tuple[str, float]], list[tuple[str, str, float]]]:
    reference, spacing = load_segmentation(label_path)
    prediction, _ = load_segmentation(prediction_path)
    if reference.shape != prediction.shape:
        raise ValueError(f"shape mismatch for {subject_id}: reference={reference.shape}, prediction={prediction.shape}")

    subject_dice: list[float] = []
    subject_nsd: list[float] = []
    subject_small_dice: list[float] = []
    subject_small_nsd: list[float] = []
    class_metric_rows: list[tuple[str, str, float]] = []

    for class_name, label in labels.items():
        dice = dice_score(reference, prediction, label)
        nsd = normalised_surface_dice(reference, prediction, label, tolerance)
        class_metric_rows.extend([(class_name, "Dice", dice), (class_name, "NSD", nsd)])
        subject_dice.append(dice)
        subject_nsd.append(nsd)
        if class_name in small_classes:
            subject_small_dice.append(dice)
            subject_small_nsd.append(nsd)

    subject_metric_rows = [
        ("Dice", nanmean(subject_dice)),
        ("NSD", nanmean(subject_nsd)),
        ("Dice_small", nanmean(subject_small_dice)),
        ("NSD_small", nanmean(subject_small_nsd)),
    ]

    return subject_metric_rows, class_metric_rows


def compute_case_metrics(
    case_args: tuple[str, Path, Path, dict[str, int], set[str], float],
) -> tuple[str, list[tuple[str, float]], list[tuple[str, str, float]]]:
    subject_id, label_path, prediction_path, labels, small_classes, tolerance = case_args
    subject_metric_rows, class_metric_rows = compute_subject_metric_rows(
        subject_id=subject_id,
        label_path=label_path,
        prediction_path=prediction_path,
        labels=labels,
        small_classes=small_classes,
        tolerance=tolerance,
    )
    return subject_id, subject_metric_rows, class_metric_rows


def write_subject_metrics(
    nnunet_raw: Path,
    nnunet_results: Path,
    output_dir: Path,
    tolerance: float,
    max_cases: int | None = None,
    workers: int = 1,
    seed_label: str = "single",
) -> tuple[Path, Path, Path]:
    require_metric_dependencies()
    output_dir.mkdir(parents=True, exist_ok=True)
    subject_csv, class_csv, validation_csv = output_paths(output_dir, seed_label)

    subject_rows: list[dict[str, str]] = []
    class_rows: list[dict[str, str]] = []
    validation_rows: list[dict[str, str]] = []
    small_classes = set(SMALL_CLASS_NAMES)

    for train_id, train_dataset in DATASETS.items():
        train_label = TRAIN_LABELS[train_dataset]
        for test_dataset, test_label in TEST_LABELS.items():
            dataset_dir = nnunet_raw / test_dataset
            label_dir = dataset_dir / "labelsTs"
            labels = label_mapping(dataset_dir / "dataset.json")
            class_names = list(labels)

            for trainer in TRAINER_ORDER:
                method = METHOD_LABELS[trainer]
                pred_dir = prediction_dir(dataset_dir, train_id, trainer)
                cases = validate_case_sets(label_dir, pred_dir, max_cases)
                print(
                    f"computing subject metrics: train={train_label} test={test_label} "
                    f"method={method} cases={len(cases)} workers={workers}",
                    flush=True,
                )
                per_class_values: dict[str, dict[str, list[float]]] = {
                    class_name: {"Dice": [], "NSD": []} for class_name in class_names
                }

                case_args = [
                    (
                        subject_id,
                        label_dir / f"{subject_id}.nii.gz",
                        pred_dir / f"{subject_id}.nii.gz",
                        labels,
                        small_classes,
                        tolerance,
                    )
                    for subject_id in cases
                ]
                if workers == 1:
                    case_results = [compute_case_metrics(args) for args in case_args]
                else:
                    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
                        case_results = list(executor.map(compute_case_metrics, case_args))

                for subject_id, subject_metric_values, class_metric_values in case_results:
                    for class_name, metric, value in class_metric_values:
                        per_class_values[class_name][metric].append(value)
                        class_rows.append(
                            {
                                "train_dataset": train_label,
                                "test_dataset": test_label,
                                "subject_id": subject_id,
                                "seed": seed_label,
                                "method": method,
                                "class_name": class_name,
                                "metric": metric,
                                "value": csv_value(value),
                            }
                        )
                    for metric, value in subject_metric_values:
                        subject_rows.append(
                            {
                                "train_dataset": train_label,
                                "test_dataset": test_label,
                                "subject_id": subject_id,
                                "seed": seed_label,
                                "method": method,
                                "metric": metric,
                                "value": csv_value(value),
                            }
                        )

                computed: dict[str, float] = {}
                computed["Dice"] = nanmean([nanmean(per_class_values[name]["Dice"]) for name in class_names]) * 100.0
                computed["NSD"] = nanmean([nanmean(per_class_values[name]["NSD"]) for name in class_names]) * 100.0
                computed["Dice_small"] = (
                    nanmean([nanmean(per_class_values[name]["Dice"]) for name in class_names if name in small_classes])
                    * 100.0
                )
                computed["NSD_small"] = (
                    nanmean([nanmean(per_class_values[name]["NSD"]) for name in class_names if name in small_classes])
                    * 100.0
                )
                score_rows = read_score_file(find_score_file(nnunet_results, test_dataset, trainer, train_id))
                expected = {
                    "Dice": mean_score(score_rows, "dice"),
                    "NSD": mean_score(score_rows, "surface_dice_3"),
                    "Dice_small": mean_score(score_rows, "dice", small_classes),
                    "NSD_small": mean_score(score_rows, "surface_dice_3", small_classes),
                }
                for metric in computed:
                    validation_rows.append(
                        {
                            "train_dataset": train_label,
                            "test_dataset": test_label,
                            "method": method,
                            "metric": metric,
                            "computed_value": csv_value(computed[metric]),
                            "score_file_value": csv_value(expected[metric]),
                            "absolute_difference": csv_value(abs(computed[metric] - expected[metric])),
                        }
                    )

    write_csv(
        subject_csv,
        ["train_dataset", "test_dataset", "subject_id", "seed", "method", "metric", "value"],
        subject_rows,
    )
    write_csv(
        class_csv,
        ["train_dataset", "test_dataset", "subject_id", "seed", "method", "class_name", "metric", "value"],
        class_rows,
    )
    write_csv(
        validation_csv,
        ["train_dataset", "test_dataset", "method", "metric", "computed_value", "score_file_value", "absolute_difference"],
        validation_rows,
    )
    return subject_csv, class_csv, validation_csv


def main() -> None:
    args = parse_args()
    root = Path(args.nnunet_root).expanduser()
    nnunet_raw = root / "nnUNet_raw"
    nnunet_results = root / "nnUNet_results"
    print(f"nnUNet_raw:     {nnunet_raw}")
    print(f"nnUNet_results: {nnunet_results}")
    subject_csv, class_csv, validation_csv = write_subject_metrics(
        nnunet_raw=nnunet_raw,
        nnunet_results=nnunet_results,
        output_dir=Path(args.output_dir).expanduser(),
        tolerance=args.nsd_tolerance,
        max_cases=args.max_cases,
        workers=args.workers,
    )
    print(f"wrote {subject_csv}")
    print(f"wrote {class_csv}")
    print(f"wrote {validation_csv}")
    print("done")


if __name__ == "__main__":
    main()
