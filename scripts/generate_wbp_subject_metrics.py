#!/usr/bin/env python3
"""Generate subject-level WBP metrics from retained nnU-Net predictions."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import importlib
import json
import math
import os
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

TRAIN_LABELS = {
    "Dataset2154_mind_remap": "MB59",
    "Dataset3062_mindaomic_remap": "AOMIC",
    "Dataset3072_mindixi_remap": "IXI",
}

TEST_LABELS = {
    "Dataset2154_mind_remap": "IXI",
    "Dataset3062_mindaomic_remap": "MB42",
    "Dataset3072_mindixi_remap": "AOMIC",
}

TRAINER_ORDER = [
    "nnUNetTrainerBaselineLossNoMirroring",
    "nnUNetTrainerTreeWeightedCE_plus_DiceLoss_6LevelHierarchy_NoMirroring",
    "nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring",
]

PRIORITY1_TRAINER_ORDER = [
    "nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring",
    "nnUNetTrainerHierarchicalCrossEntropyLoss_5LevelHierarchy_NoMirroring",
]

KNOWN_TRAINER_ORDER = TRAINER_ORDER + PRIORITY1_TRAINER_ORDER

METHOD_LABELS = {
    "nnUNetTrainerBaselineLossNoMirroring": "L_seg",
    "nnUNetTrainerTreeWeightedCE_plus_DiceLoss_6LevelHierarchy_NoMirroring": "L_twce+seg",
    "nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring": "L_wass+seg",
    "nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring": "L_gwdl",
    "nnUNetTrainerHierarchicalCrossEntropyLoss_5LevelHierarchy_NoMirroring": "L_hxe+seg",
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


def existing_path(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.exists() else None


def infer_nnunet_root(value: str | None) -> Path:
    candidates = [
        existing_path(value),
        existing_path(os.environ.get("NNUNET_ROOT")),
        existing_path(os.environ.get("nnUNet_root")),
        existing_path(str(Path.cwd())),
        existing_path("/nfs/home/jwang/nnunet"),
        existing_path("/home/jwang/nnunet"),
    ]
    for candidate in candidates:
        if candidate and (candidate / "nnUNet_raw").exists() and (candidate / "nnUNet_results").exists():
            return candidate
    if value:
        return Path(value).expanduser()
    return Path("/nfs/home/jwang/nnunet")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--nnunet-root", default=None, help="Directory containing nnUNet_raw and nnUNet_results.")
    parser.add_argument("--nnunet-raw", default=None, help="Override path to nnUNet_raw.")
    parser.add_argument("--nnunet-results", default=None, help="Override path to nnUNet_results.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for subject-level WBP metric CSV outputs.")
    parser.add_argument(
        "--metrics",
        default="dice,nsd",
        help="Comma-separated metrics to compute: dice, nsd. Use 'dice' for a fast pairing/aggregation check.",
    )
    parser.add_argument("--nsd-tolerance", type=float, default=3.0, help="NSD surface tolerance in millimetres.")
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Debug option: limit the number of test cases per train/test/trainer combination.",
    )
    parser.add_argument("--train-ids", default=None, help="Comma-separated train IDs. Default: all WBP train IDs.")
    parser.add_argument(
        "--test-datasets",
        default=None,
        help="Comma-separated test dataset names. Default: all WBP test datasets.",
    )
    parser.add_argument(
        "--trainers",
        default=None,
        help=(
            "Comma-separated trainer class names. Default: current WBP table trainers. "
            "After predictions exist, Priority 1 trainers can be selected explicitly: "
            f"{', '.join(PRIORITY1_TRAINER_ORDER)}."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("WBP_METRIC_WORKERS", "1")),
        help="Number of CPU worker processes for per-subject metric computation. Default: WBP_METRIC_WORKERS or 1.",
    )
    parser.add_argument(
        "--seed-label",
        default="single",
        help="Seed label to write into every metric row. Use 'single' for the original Priority 2 outputs.",
    )
    parser.add_argument(
        "--prediction-folder-template",
        default="labelsTs_predicted_{train_id}/{trainer}",
        help=(
            "Prediction directory template relative to each test dataset directory. "
            "Available fields: train_id, train_dataset, seed, trainer, method."
        ),
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def require_metric_dependencies(metrics: set[str]) -> None:
    if MISSING_NIBABEL is not None:
        raise ModuleNotFoundError(
            f"missing Python dependency for subject metric generation: {MISSING_NIBABEL.name}. "
            "Run this script inside the nnU-Net environment."
        ) from MISSING_NIBABEL
    if "nsd" in metrics and MISSING_SURFACE_DISTANCE is not None:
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


def normalised_surface_dice(
    reference: np.ndarray,
    prediction: np.ndarray,
    label: int,
    spacing: tuple[float, ...],
    tolerance: float,
) -> float:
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


def parse_csv_filter(value: str | None) -> set[str] | None:
    if value is None:
        return None
    return {item.strip() for item in value.split(",") if item.strip()}


def parse_metric_filter(value: str) -> set[str]:
    metrics = {item.strip().lower() for item in value.split(",") if item.strip()}
    valid_metrics = {"dice", "nsd"}
    unknown = metrics - valid_metrics
    if unknown:
        raise ValueError(f"unknown metrics: {sorted(unknown)}. Valid metrics are: {sorted(valid_metrics)}")
    if not metrics:
        raise ValueError("at least one metric must be selected")
    return metrics


def selected_trainer_order(trainer_filter: set[str] | None) -> list[str]:
    if trainer_filter is None:
        return list(TRAINER_ORDER)
    unknown_trainers = sorted(trainer_filter - set(KNOWN_TRAINER_ORDER))
    if unknown_trainers:
        raise ValueError(
            "unknown trainers: "
            f"{', '.join(unknown_trainers)}. "
            "Valid trainers are: "
            f"{', '.join(KNOWN_TRAINER_ORDER)}"
        )
    return [trainer for trainer in KNOWN_TRAINER_ORDER if trainer in trainer_filter]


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


def prediction_dir_from_template(
    dataset_dir: Path,
    template: str,
    train_id: str,
    train_dataset: str,
    seed_label: str,
    trainer: str,
) -> Path:
    method = METHOD_LABELS[trainer]
    try:
        relative_path = template.format(
            train_id=train_id,
            train_dataset=train_dataset,
            seed=seed_label,
            trainer=trainer,
            method=method,
        )
    except KeyError as exc:
        raise ValueError(
            f"unknown prediction folder template field {{{exc.args[0]}}}; "
            "valid fields are train_id, train_dataset, seed, trainer, method"
        ) from exc
    path = Path(relative_path).expanduser()
    return path if path.is_absolute() else dataset_dir / path


def validate_case_sets(label_dir: Path, prediction_dir: Path, max_cases: int | None = None) -> list[str]:
    label_cases = {case_id(path): path for path in sorted(label_dir.glob("*.nii.gz"))}
    prediction_cases = {case_id(path): path for path in sorted(prediction_dir.glob("*.nii.gz"))}
    missing_predictions = sorted(set(label_cases) - set(prediction_cases))
    extra_predictions = sorted(set(prediction_cases) - set(label_cases))
    if missing_predictions or extra_predictions:
        raise ValueError(
            f"prediction/label case mismatch for {prediction_dir}: "
            f"missing={missing_predictions[:5]}, extra={extra_predictions[:5]}"
        )
    cases = sorted(label_cases)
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
    compute_dice: bool,
    compute_nsd: bool,
) -> tuple[list[tuple[str, float]], list[tuple[str, str, float]]]:
    reference, spacing = load_segmentation(label_path)
    prediction, pred_spacing = load_segmentation(prediction_path)
    if reference.shape != prediction.shape:
        raise ValueError(f"shape mismatch for {subject_id}: reference={reference.shape}, prediction={prediction.shape}")
    if len(spacing) != len(pred_spacing) or any(abs(a - b) > 1e-5 for a, b in zip(spacing, pred_spacing)):
        raise ValueError(f"spacing mismatch for {subject_id}: reference={spacing}, prediction={pred_spacing}")

    subject_dice: list[float] = []
    subject_nsd: list[float] = []
    subject_small_dice: list[float] = []
    subject_small_nsd: list[float] = []
    class_metric_rows: list[tuple[str, str, float]] = []

    for class_name, label in labels.items():
        if compute_dice:
            dice = dice_score(reference, prediction, label)
            class_metric_rows.append((class_name, "Dice", dice))
            subject_dice.append(dice)
            if class_name in small_classes:
                subject_small_dice.append(dice)
        if compute_nsd:
            nsd = normalised_surface_dice(reference, prediction, label, spacing, tolerance)
            class_metric_rows.append((class_name, "NSD", nsd))
            subject_nsd.append(nsd)
            if class_name in small_classes:
                subject_small_nsd.append(nsd)

    subject_metric_rows: list[tuple[str, float]] = []
    if compute_dice:
        subject_metric_rows.extend(
            [
                ("Dice", nanmean(subject_dice)),
                ("Dice_small", nanmean(subject_small_dice)),
            ]
        )
    if compute_nsd:
        subject_metric_rows.extend(
            [
                ("NSD", nanmean(subject_nsd)),
                ("NSD_small", nanmean(subject_small_nsd)),
            ]
        )

    return subject_metric_rows, class_metric_rows


def compute_case_metrics(
    case_args: tuple[str, Path, Path, dict[str, int], set[str], float, bool, bool],
) -> tuple[str, list[tuple[str, float]], list[tuple[str, str, float]]]:
    subject_id, label_path, prediction_path, labels, small_classes, tolerance, compute_dice, compute_nsd = case_args
    subject_metric_rows, class_metric_rows = compute_subject_metric_rows(
        subject_id=subject_id,
        label_path=label_path,
        prediction_path=prediction_path,
        labels=labels,
        small_classes=small_classes,
        tolerance=tolerance,
        compute_dice=compute_dice,
        compute_nsd=compute_nsd,
    )
    return subject_id, subject_metric_rows, class_metric_rows


def write_subject_metrics(
    nnunet_raw: Path,
    nnunet_results: Path,
    output_dir: Path,
    tolerance: float,
    metrics: set[str] | None = None,
    max_cases: int | None = None,
    train_id_filter: set[str] | None = None,
    test_dataset_filter: set[str] | None = None,
    trainer_filter: set[str] | None = None,
    workers: int = 1,
    seed_label: str = "single",
    prediction_folder_template: str = "labelsTs_predicted_{train_id}/{trainer}",
) -> tuple[Path, Path, Path]:
    metrics = metrics or {"dice", "nsd"}
    require_metric_dependencies(metrics)
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    compute_dice = "dice" in metrics
    compute_nsd = "nsd" in metrics
    output_dir.mkdir(parents=True, exist_ok=True)
    subject_csv, class_csv, validation_csv = output_paths(output_dir, seed_label)

    subject_rows: list[dict[str, str]] = []
    class_rows: list[dict[str, str]] = []
    validation_rows: list[dict[str, str]] = []
    small_classes = set(SMALL_CLASS_NAMES)

    for train_id, train_dataset in DATASETS.items():
        if train_id_filter is not None and train_id not in train_id_filter:
            continue
        train_label = TRAIN_LABELS[train_dataset]
        for test_dataset, test_label in TEST_LABELS.items():
            if test_dataset_filter is not None and test_dataset not in test_dataset_filter:
                continue
            dataset_dir = nnunet_raw / test_dataset
            label_dir = dataset_dir / "labelsTs"
            labels = label_mapping(dataset_dir / "dataset.json")
            class_names = list(labels)

            for trainer in selected_trainer_order(trainer_filter):
                method = METHOD_LABELS[trainer]
                prediction_dir = prediction_dir_from_template(
                    dataset_dir=dataset_dir,
                    template=prediction_folder_template,
                    train_id=train_id,
                    train_dataset=train_dataset,
                    seed_label=seed_label,
                    trainer=trainer,
                )
                if not prediction_dir.exists():
                    raise FileNotFoundError(f"missing prediction directory: {prediction_dir}")
                cases = validate_case_sets(label_dir, prediction_dir, max_cases)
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
                        prediction_dir / f"{subject_id}.nii.gz",
                        labels,
                        small_classes,
                        tolerance,
                        compute_dice,
                        compute_nsd,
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
                if compute_dice:
                    computed["Dice"] = nanmean([nanmean(per_class_values[name]["Dice"]) for name in class_names]) * 100.0
                    computed["Dice_small"] = (
                        nanmean([nanmean(per_class_values[name]["Dice"]) for name in class_names if name in small_classes])
                        * 100.0
                    )
                if compute_nsd:
                    computed["NSD"] = nanmean([nanmean(per_class_values[name]["NSD"]) for name in class_names]) * 100.0
                    computed["NSD_small"] = (
                        nanmean([nanmean(per_class_values[name]["NSD"]) for name in class_names if name in small_classes])
                        * 100.0
                    )
                score_rows = read_score_file(find_score_file(nnunet_results, test_dataset, trainer, train_id))
                expected: dict[str, float] = {}
                if compute_dice:
                    expected["Dice"] = mean_score(score_rows, "dice")
                    expected["Dice_small"] = mean_score(score_rows, "dice", small_classes)
                if compute_nsd:
                    expected["NSD"] = mean_score(score_rows, "surface_dice_3")
                    expected["NSD_small"] = mean_score(score_rows, "surface_dice_3", small_classes)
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
    root = infer_nnunet_root(args.nnunet_root)
    nnunet_raw = Path(args.nnunet_raw).expanduser() if args.nnunet_raw else root / "nnUNet_raw"
    nnunet_results = Path(args.nnunet_results).expanduser() if args.nnunet_results else root / "nnUNet_results"
    print(f"nnUNet_raw:     {nnunet_raw}")
    print(f"nnUNet_results: {nnunet_results}")
    subject_csv, class_csv, validation_csv = write_subject_metrics(
        nnunet_raw=nnunet_raw,
        nnunet_results=nnunet_results,
        output_dir=Path(args.output_dir).expanduser(),
        tolerance=args.nsd_tolerance,
        metrics=parse_metric_filter(args.metrics),
        max_cases=args.max_cases,
        train_id_filter=parse_csv_filter(args.train_ids),
        test_dataset_filter=parse_csv_filter(args.test_datasets),
        trainer_filter=parse_csv_filter(args.trainers),
        workers=args.workers,
        seed_label=args.seed_label,
        prediction_folder_template=args.prediction_folder_template,
    )
    print(f"wrote {subject_csv}")
    print(f"wrote {class_csv}")
    print(f"wrote {validation_csv}")
    print("done")


if __name__ == "__main__":
    main()
