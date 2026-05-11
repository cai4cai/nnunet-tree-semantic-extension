import csv
import sys
from argparse import Namespace
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import generate_wbp_paper_assets as assets


def test_resolve_paths_defaults_to_staged_inputs(tmp_path):
    args = Namespace(paper_root=str(tmp_path / "paper"))

    paths = assets.resolve_paths(args)

    assert paths.input_root == assets.REPO_ROOT / "outputs" / "wbp_paper_assets"
    assert paths.nnunet_raw == paths.input_root / "nnUNet_raw"
    assert paths.nnunet_results == paths.input_root / "nnUNet_results"


def test_wbp_table_uses_baseline_gwdl_twce_and_wasserstein_losses():
    assert assets.TRAINER_ORDER == [
        "nnUNetTrainerBaselineLossNoMirroring",
        "nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring",
        "nnUNetTrainerTreeWeightedCE_plus_DiceLoss_6LevelHierarchy_NoMirroring",
        "nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring",
    ]
    assert list(assets.TRAINERS.values()) == [
        r"$\loss_{seg}$",
        r"$\loss_{gwdl}$",
        r"$\loss_{twce+seg}$",
        r"$\loss_{wass+seg}$",
    ]


def test_wbp_table_multirow_matches_number_of_losses(tmp_path):
    rows = {}
    for train_index, train in enumerate(assets.TRAIN_ORDER, start=1):
        for trainer_index, trainer_key in enumerate(assets.TRAINER_ORDER, start=1):
            trainer = assets.TRAINERS[trainer_key]
            for test_index, test in enumerate(assets.TEST_ORDER, start=1):
                value = train_index * 10 + trainer_index + test_index / 10
                rows[(train, trainer, test)] = {
                    "dice": value,
                    "nsd": value,
                    "sdice": value,
                    "snsd": value,
                }

    output_path = assets.write_latex_tabular(
        assets.Paths(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, tmp_path),
        rows,
    )

    assert rf"\multirow{{{len(assets.TRAINER_ORDER)}}}{{*}}{{MB59}}" in output_path.read_text(encoding="utf-8")


def test_wbp_table_adds_holm_markers_from_paired_sample_l1_table(tmp_path):
    rows = {}
    for train in assets.TRAIN_ORDER:
        for trainer_key in assets.TRAINER_ORDER:
            trainer = assets.TRAINERS[trainer_key]
            for test in assets.TEST_ORDER:
                rows[(train, trainer, test)] = {
                    "dice": 70.0,
                    "nsd": 80.0,
                    "sdice": 50.0,
                    "snsd": 60.0,
                }

    marker_csv = tmp_path / "wbp_paired_sample_tests.csv"
    with marker_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "comparison",
                "train_dataset",
                "test_dataset",
                "metric",
                "n_subjects",
                "mean_difference",
                "median_difference",
                "test_statistic",
                "p_value_raw",
                "p_value_holm",
                "correction_family_size",
                "significance_marker",
            ],
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "comparison": "L_wass+seg vs L_seg",
                    "train_dataset": "MB59",
                    "test_dataset": "AOMIC",
                    "metric": "NSD",
                    "n_subjects": "46",
                    "mean_difference": "0.01",
                    "median_difference": "0.01",
                    "test_statistic": "4.0",
                    "p_value_raw": "0.001",
                    "p_value_holm": "0.02",
                    "correction_family_size": "72",
                    "significance_marker": "*",
                },
                {
                    "comparison": "L_twce+seg vs L_seg",
                    "train_dataset": "MB59",
                    "test_dataset": "MB42",
                    "metric": "Dice",
                    "n_subjects": "42",
                    "mean_difference": "0.01",
                    "median_difference": "0.01",
                    "test_statistic": "4.0",
                    "p_value_raw": "0.001",
                    "p_value_holm": "0.20",
                    "correction_family_size": "72",
                    "significance_marker": "",
                },
            ]
        )

    output_path = assets.write_latex_tabular(
        assets.Paths(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, tmp_path),
        rows,
        marker_csv,
    )
    table = output_path.read_text(encoding="utf-8")

    assert r"$\loss_{wass+seg}$ & \textbf{70.0} & \textbf{70.0}" in table
    assert r"\textbf{80.0}\textsuperscript{*}" in table
    assert r"\textbf{80.0}\textsuperscript{*} & \textbf{80.0}" in table
    assert r"\textbf{70.0}\textsuperscript" not in table


def test_paired_sample_csv_is_rendered_as_longtable_body(tmp_path):
    csv_path = tmp_path / "wbp_paired_sample_tests.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "comparison",
                "train_dataset",
                "test_dataset",
                "metric",
                "n_subjects",
                "mean_difference",
                "median_difference",
                "test_statistic",
                "p_value_raw",
                "p_value_holm",
                "correction_family_size",
                "significance_marker",
            ],
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "comparison": "L_wass+seg vs L_seg",
                    "train_dataset": "MB59",
                    "test_dataset": "IXI",
                    "metric": "Dice_small",
                    "n_subjects": "42",
                    "mean_difference": "0.01320724823",
                    "median_difference": "0.00959907195",
                    "test_statistic": "3.630776395",
                    "p_value_raw": "0.000777181289",
                    "p_value_holm": "0.02020671351",
                    "correction_family_size": "72",
                    "significance_marker": "*",
                },
                {
                    "comparison": "L_twce+seg vs L_seg",
                    "train_dataset": "IXI",
                    "test_dataset": "MB42",
                    "metric": "NSD",
                    "n_subjects": "46",
                    "mean_difference": "-0.0017",
                    "median_difference": "-0.0017",
                    "test_statistic": "-2.1",
                    "p_value_raw": "0.04",
                    "p_value_holm": "0.08",
                    "correction_family_size": "72",
                    "significance_marker": "",
                },
            ]
        )

    output_path = assets.write_paired_sample_tests_latex(
        assets.Paths(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, tmp_path),
        csv_path,
    )

    assert output_path.read_text(encoding="utf-8") == "\n".join(
        [
            r"$\loss_{wass+seg}$ vs $\loss_{seg}$ & MB59 & IXI & Dice\_small & 42 & 0.0132 & 0.0096 & * & * \\",
            r"$\loss_{twce+seg}$ vs $\loss_{seg}$ & IXI & MB42 & NSD & 46 & -0.0017 & -0.0017 & * & ns \\",
            r"\bottomrule",
            "",
        ]
    )
