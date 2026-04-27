#!/usr/bin/env python3
"""Generate WBP paper assets from nnU-Net outputs.

This script replaces the WBP parts of the exploratory notebooks:

* result_tables.ipynb
* visualise_ground_truth.ipynb
* visualise_prediction_all_levels.ipynb
* confusion_matrix.ipynb

HSI tables and figures are intentionally left untouched.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hierarchy.config import Reader

MISSING_DEPENDENCY: ModuleNotFoundError | None = None
plt: Any = None
nib: Any = None
torch: Any = None
BoundaryNorm: Any = None
ListedColormap: Any = None
get_direc_adj_mat: Any = None
get_nb_levels_and_leaf_nodes: Any = None
get_powerseries_mat: Any = None
get_prob_all_node: Any = None
json_to_edge_list: Any = None

try:
    matplotlib: Any = importlib.import_module("matplotlib")

    matplotlib.use("Agg")

    plt = importlib.import_module("matplotlib.pyplot")
    nib = importlib.import_module("nibabel")
    torch = importlib.import_module("torch")
    colors: Any = importlib.import_module("matplotlib.colors")
    BoundaryNorm = colors.BoundaryNorm
    ListedColormap = colors.ListedColormap

    from hierarchy.utils.utils import (  # noqa: E402
        get_direc_adj_mat,
        get_nb_levels_and_leaf_nodes,
        get_powerseries_mat,
        get_prob_all_node,
        json_to_edge_list,
    )
except ModuleNotFoundError as exc:
    MISSING_DEPENDENCY = exc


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

TRAIN_ORDER = ["MB59", "AOMIC", "IXI"]
TEST_ORDER = ["MB42", "AOMIC", "IXI"]

TRAINERS = {
    "nnUNetTrainerBaselineLossNoMirroring": r"$\loss_{seg}$",
    "nnUNetTrainerTreeWeightedCE_plus_DiceLoss_6LevelHierarchy_NoMirroring": r"$\loss_{twce+seg}$",
    "nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring": r"$\loss_{wass+seg}$",
}

TRAINER_ORDER = [
    "nnUNetTrainerBaselineLossNoMirroring",
    "nnUNetTrainerTreeWeightedCE_plus_DiceLoss_6LevelHierarchy_NoMirroring",
    "nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring",
]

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

CONFUSION_CLASS_NAMES = [
    "Left-Inf-Lat-Vent",
    "Left-vessel",
    "Left-choroid-plexus",
    "Right-vessel",
    "Right-choroid-plexus",
    "5th-Ventricle",
    "WM-hypointensities",
    "non-WM-hypointensities",
    "Optic-Chiasm",
    "ctx-lh-unknown",
    "ctx-rh-unknown",
]


@dataclass(frozen=True)
class Paths:
    nnunet_raw: Path
    nnunet_results: Path
    paper_root: Path
    figure_root: Path
    table_dir: Path


class ScoreRow(TypedDict):
    class_name: str
    metric: str
    score: float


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nnunet-root",
        default=None,
        help="Directory containing nnUNet_raw and nnUNet_results.",
    )
    parser.add_argument("--nnunet-raw", default=None, help="Override path to nnUNet_raw.")
    parser.add_argument("--nnunet-results", default=None, help="Override path to nnUNet_results.")
    parser.add_argument(
        "--paper-root",
        default="/home/jwang/Frontiers-in-AI",
        help="Root of the Frontiers-in-AI paper repository.",
    )
    parser.add_argument("--case-id", default="mindaomic_0172", help="AOMIC test case used for qualitative WBP panels.")
    parser.add_argument("--slice-idx", type=int, default=83, help="Axial slice index for qualitative WBP panels.")
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Generate every available asset and warn instead of failing when an input is missing.",
    )
    parser.add_argument("--tables-only", action="store_true", help="Regenerate only the WBP LaTeX table.")
    parser.add_argument("--figures-only", action="store_true", help="Regenerate only the WBP figures.")
    args = parser.parse_args()
    if args.tables_only and args.figures_only:
        parser.error("--tables-only and --figures-only cannot be used together.")
    return args


def resolve_paths(args: argparse.Namespace) -> Paths:
    root = infer_nnunet_root(args.nnunet_root)
    nnunet_raw = (
        Path(args.nnunet_raw).expanduser()
        if args.nnunet_raw
        else Path(os.environ.get("nnUNet_raw") or root / "nnUNet_raw").expanduser()
    )
    nnunet_results = (
        Path(args.nnunet_results).expanduser()
        if args.nnunet_results
        else Path(os.environ.get("nnUNet_results") or root / "nnUNet_results").expanduser()
    )
    paper_root = Path(args.paper_root).expanduser()
    figure_root = paper_root / "figures"
    table_dir = paper_root / "table"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)
    return Paths(nnunet_raw, nnunet_results, paper_root, figure_root, table_dir)


def require(path: Path, skip_missing: bool) -> bool:
    if path.exists():
        return True
    message = f"missing input: {path}"
    if skip_missing:
        print(f"WARNING: {message}")
        return False
    raise FileNotFoundError(message)


def require_figure_dependencies(skip_missing: bool) -> bool:
    if MISSING_DEPENDENCY is None:
        return True
    message = (
        "missing Python dependency for figure generation: "
        f"{MISSING_DEPENDENCY.name}. Run this script inside the nnU-Net environment."
    )
    if skip_missing:
        print(f"WARNING: {message}")
        return False
    raise ModuleNotFoundError(message)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_score_file(path: Path) -> list[ScoreRow]:
    rows: list[ScoreRow] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            class_name, metric, score = line.split(" ")
            rows.append(
                {
                    "class_name": class_name,
                    "metric": metric.rstrip(":"),
                    "score": float(score),
                }
            )
    return rows


def mean_score(rows: list[ScoreRow], metric: str, class_names: set[str] | None = None) -> float:
    values = [
        row["score"]
        for row in rows
        if row["metric"] == metric and (class_names is None or row["class_name"] in class_names)
    ]
    if not values:
        return float("nan")
    return float(np.mean(values) * 100.0)


def collect_wbp_results(paths: Paths) -> dict[tuple[str, str, str], dict[str, float]]:
    rows: dict[tuple[str, str, str], dict[str, float]] = {}
    small_classes = set(SMALL_CLASS_NAMES)

    for train_id, train_dataset in DATASETS.items():
        score_files = sorted(paths.nnunet_results.rglob(f"score_{train_id}.txt"))
        for score_file in score_files:
            try:
                test_dataset = score_file.parts[-3]
                trainer = score_file.parts[-2].removesuffix(PLAN_SUFFIX)
            except IndexError:
                continue
            if trainer not in TRAINERS:
                continue
            if train_dataset not in TRAIN_LABELS or test_dataset not in TEST_LABELS:
                continue

            scores = read_score_file(score_file)
            rows[(TRAIN_LABELS[train_dataset], TRAINERS[trainer], TEST_LABELS[test_dataset])] = {
                "dice": mean_score(scores, "dice"),
                "nsd": mean_score(scores, "surface_dice_3"),
                "sdice": mean_score(scores, "dice", small_classes),
                "snsd": mean_score(scores, "surface_dice_3", small_classes),
            }

    return rows


def format_number(value: float) -> str:
    if np.isnan(value):
        return "--"
    return f"{value:.1f}"


def best_mask(values: list[str]) -> list[bool]:
    parsed = [float(value) if value != "--" else float("-inf") for value in values]
    if all(np.isneginf(parsed)):
        return [False] * len(values)
    best = max(parsed)
    return [value == best for value in parsed]


def build_table_cells(rows: dict[tuple[str, str, str], dict[str, float]]) -> dict[tuple[str, str], list[str]]:
    metrics = ["dice", "nsd", "sdice", "snsd"]
    cells: dict[tuple[str, str], list[str]] = {}

    for train in TRAIN_ORDER:
        for trainer_key in TRAINER_ORDER:
            trainer = TRAINERS[trainer_key]
            row: list[str] = []
            for metric in metrics:
                values = [rows.get((train, trainer, test), {}).get(metric, float("nan")) for test in TEST_ORDER]
                values.append(float(np.nanmean(values)) if not all(np.isnan(values)) else float("nan"))
                row.extend(format_number(value) for value in values)
            cells[(train, trainer)] = row

        for col in range(16):
            trainer_rows = [cells[(train, TRAINERS[key])][col] for key in TRAINER_ORDER]
            for is_best, trainer_key in zip(best_mask(trainer_rows), TRAINER_ORDER):
                if is_best and cells[(train, TRAINERS[trainer_key])][col] != "--":
                    value = cells[(train, TRAINERS[trainer_key])][col]
                    cells[(train, TRAINERS[trainer_key])][col] = rf"\textbf{{{value}}}"

    return cells


def write_latex_tabular(paths: Paths, rows: dict[tuple[str, str, str], dict[str, float]]) -> Path:
    cells = build_table_cells(rows)
    output_path = paths.table_dir / "wbp_results_tabular.tex"

    lines = [
        r"\begin{tabular}{c c cccc cccc cccc cccc}",
        r"\toprule",
        r"& &",
        r"\multicolumn{4}{c}{$\boldsymbol{\Dice}\uparrow$} &",
        r"\multicolumn{4}{c}{$\boldsymbol{\NSD}\uparrow$} &",
        r"\multicolumn{4}{c}{$\boldsymbol{\SDice}\uparrow$} &",
        r"\multicolumn{4}{c}{$\boldsymbol{\SNSD}\uparrow$}\\",
        r"\cmidrule(lr){3-6}",
        r"\cmidrule(lr){7-10}",
        r"\cmidrule(lr){11-14}",
        r"\cmidrule(lr){15-18}",
        r"\textbf{Train}",
        r"& \textbf{Loss} & MB42 & AOMIC & IXI & Avg. & MB42 & AOMIC & IXI & Avg. & MB42 & AOMIC & IXI & Avg. & MB42 & AOMIC & IXI & Avg.\\",
        r"\midrule",
    ]

    for train_index, train in enumerate(TRAIN_ORDER):
        if train_index:
            lines.append(r"\midrule")
        for trainer_index, trainer_key in enumerate(TRAINER_ORDER):
            trainer = TRAINERS[trainer_key]
            values = " & ".join(cells[(train, trainer)])
            if trainer_index == 0:
                lines.append(rf"\multirow{{3}}{{*}}{{{train}}} & {trainer} & {values} \\")
            else:
                lines.append(rf"& {trainer} & {values} \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def map_label(data: np.ndarray, level: int, hierarchy: Reader) -> np.ndarray:
    root = hierarchy.dataset_config["Label mapping"]
    node_idx = hierarchy.generate_node_index()
    padded_tree = hierarchy.to_uniform_depth(root)
    mapping = hierarchy.map_leaf_to_level(padded_tree, leaf_subset=None, node_idx=node_idx, level=level)
    return np.vectorize(lambda x: mapping[int(x)])(data)


def build_cmap(node_index: dict[str, int], color_profile: dict[str, str]) -> tuple[Any, Any]:
    max_id = max(node_index.values())
    colors = ["#000000"] * (max_id + 1)
    for name, idx in node_index.items():
        if name in color_profile:
            colors[idx] = color_profile[name]
    cmap = ListedColormap(colors, name="label_cmap")
    norm = BoundaryNorm(np.arange(max_id + 2) - 0.5, cmap.N)
    return cmap, norm


def save_panel(data: np.ndarray, path: Path, cmap, norm=None, arrow: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(2, 2))
    ax.imshow(data, cmap=cmap, norm=norm, interpolation="nearest")
    if arrow:
        ax.arrow(55, 170, 7, -20, width=1.5, head_width=10, head_length=8, color="white", length_includes_head=True)
    ax.axis("off")
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def generate_ground_truth(paths: Paths, case_id: str, slice_idx: int, skip_missing: bool) -> None:
    if not require_figure_dependencies(skip_missing):
        return
    dataset = "Dataset3062_mindaomic_remap"
    raw_dataset = paths.nnunet_raw / dataset
    image_path = raw_dataset / "imagesTs" / f"{case_id}_0000.nii.gz"
    label_path = raw_dataset / "labelsTs" / f"{case_id}.nii.gz"
    hierarchy_path = raw_dataset / "hierarchy.json"
    color_path = raw_dataset / "color_profile.json"
    if not all(require(path, skip_missing) for path in [image_path, label_path, hierarchy_path, color_path]):
        return

    image = nib.load(str(image_path)).get_fdata()
    label = nib.load(str(label_path)).get_fdata()
    hierarchy = Reader(load_json(hierarchy_path))
    cmap, norm = build_cmap(hierarchy.generate_node_index(), load_json(color_path))
    save_dir = paths.figure_root / "example_images" / dataset / "GroundTruth"

    image_2d = np.rot90(image[:, :, slice_idx])
    label_2d = np.rot90(label[:, :, slice_idx])
    save_panel(image_2d, save_dir / "image.png", cmap="gray")
    for level in range(6):
        save_panel(map_label(label_2d, level, hierarchy), save_dir / f"level_{level}.png", cmap, norm, arrow=level > 0)


def power_series_matrix(hierarchy: Reader, hierarchy_dict: dict[str, Any]) -> Any:
    node_index = hierarchy.generate_node_index()
    edge_list = json_to_edge_list(hierarchy_dict, weight=1.0, index_mapping=node_index)
    root = node_index["Label mapping"]
    adj = get_direc_adj_mat(root, edge_list, device="cpu")
    nb_levels, _ = get_nb_levels_and_leaf_nodes(adj)
    return get_powerseries_mat(adj, nb_levels, device="cpu")


def prediction_at_level(
    probabilities: np.ndarray,
    level: int,
    hierarchy: Reader,
    hierarchy_dict: dict[str, Any],
    power_mat: Any,
    slice_idx: int,
) -> np.ndarray:
    node_index = hierarchy.generate_node_index()
    padded_tree = hierarchy.to_uniform_depth(hierarchy_dict["Label mapping"])
    probabilities_slice = probabilities[:, slice_idx : slice_idx + 1, :, :]
    prob_all_node = get_prob_all_node(torch.from_numpy(probabilities_slice).unsqueeze(0), power_mat).squeeze(0).numpy()
    level_names = hierarchy.nodes_at_level(padded_tree, target=level)
    level_indices = np.sort([node_index[name] for name in level_names])
    seg = prob_all_node[level_indices].argmax(0)[0, :, :]
    seg = np.flip(seg, axis=0)
    return np.vectorize(dict(zip(range(len(level_indices)), level_indices)).get)(seg)


def generate_predictions(paths: Paths, case_id: str, slice_idx: int, skip_missing: bool) -> None:
    if not require_figure_dependencies(skip_missing):
        return
    dataset = "Dataset3062_mindaomic_remap"
    raw_dataset = paths.nnunet_raw / dataset
    hierarchy_path = raw_dataset / "hierarchy.json"
    color_path = raw_dataset / "color_profile.json"
    image_path = raw_dataset / "imagesTs" / f"{case_id}_0000.nii.gz"
    if not all(require(path, skip_missing) for path in [hierarchy_path, color_path, image_path]):
        return

    hierarchy_dict = load_json(hierarchy_path)
    hierarchy = Reader(hierarchy_dict)
    cmap, norm = build_cmap(hierarchy.generate_node_index(), load_json(color_path))
    pmat = power_series_matrix(hierarchy, hierarchy_dict)
    image_2d = np.rot90(nib.load(str(image_path)).get_fdata()[:, :, slice_idx])

    for trainer in [
        "nnUNetTrainerBaselineLossNoMirroring",
        "nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring",
    ]:
        pred_path = raw_dataset / "labelsTs_pred" / trainer / f"{case_id}.npz"
        if not require(pred_path, skip_missing):
            continue
        probabilities = np.load(pred_path)["probabilities"]
        save_dir = paths.figure_root / "example_images" / dataset / trainer
        save_panel(image_2d, save_dir / "image.png", cmap="gray", arrow=True)
        for level in range(6):
            seg = prediction_at_level(probabilities, level, hierarchy, hierarchy_dict, pmat, slice_idx)
            save_panel(seg, save_dir / f"level_{level}.png", cmap, norm, arrow=level > 0)


def generate_confusion_matrices(paths: Paths, skip_missing: bool) -> None:
    if not require_figure_dependencies(skip_missing):
        return
    dataset = "Dataset3062_mindaomic_remap"
    dataset_json_path = paths.nnunet_raw / dataset / "dataset.json"
    if not require(dataset_json_path, skip_missing):
        return
    labels = load_json(dataset_json_path)["labels"]
    class_indices = [labels[name] for name in CONFUSION_CLASS_NAMES]

    matrices = {
        "Lseg_WBP.pdf": paths.nnunet_results
        / dataset
        / f"nnUNetTrainerBaselineLossNoMirroring{PLAN_SUFFIX}"
        / "leaf_node_confusion_matrix.pt",
        "LwassMh_WBP.pdf": paths.nnunet_results
        / dataset
        / f"nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring{PLAN_SUFFIX}"
        / "leaf_node_confusion_matrix.pt",
    }
    out_dir = paths.figure_root / "confusion_matrix"
    out_dir.mkdir(parents=True, exist_ok=True)

    sns: Any = importlib.import_module("seaborn")

    for filename, matrix_path in matrices.items():
        if not require(matrix_path, skip_missing):
            continue
        data = torch.load(matrix_path, map_location="cpu")
        data = data[class_indices][:, class_indices]
        data = data / (torch.sum(data, dim=1, keepdim=True) + 1e-6)
        fig, ax = plt.subplots(1, 1, figsize=(4, 4), layout="constrained")
        sns.heatmap(data, annot=True, ax=ax, cmap=plt.cm.Blues, cbar=False, fmt=".2f")
        ax.axis("off")
        fig.savefig(out_dir / filename, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    args = parse_args()
    paths = resolve_paths(args)

    print(f"nnUNet_raw:     {paths.nnunet_raw}")
    print(f"nnUNet_results: {paths.nnunet_results}")
    print(f"paper root:     {paths.paper_root}")

    if not args.figures_only and require(paths.nnunet_results, args.skip_missing):
        tabular_path = write_latex_tabular(paths, collect_wbp_results(paths))
        print(f"wrote {tabular_path}")

    if not args.tables_only:
        generate_ground_truth(paths, args.case_id, args.slice_idx, args.skip_missing)
        generate_predictions(paths, args.case_id, args.slice_idx, args.skip_missing)
        generate_confusion_matrices(paths, args.skip_missing)
    print("done")


if __name__ == "__main__":
    main()
