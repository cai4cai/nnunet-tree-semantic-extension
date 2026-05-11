import csv
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_wbp_paired_sample_tests import (
    TEST_DATASETS,
    generate_test_rows,
    holm_adjust,
    load_subject_metrics,
    paired_values,
    significance_marker,
)


def write_subject_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fields = ["train_dataset", "test_dataset", "subject_id", "seed", "method", "metric", "value"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metric_row(
    subject_id: str,
    method: str,
    value: float,
    train_dataset: str = "MB59",
    test_dataset: str = "IXI",
    metric: str = "Dice",
    seed: str = "single",
) -> dict[str, str]:
    return {
        "train_dataset": train_dataset,
        "test_dataset": test_dataset,
        "subject_id": subject_id,
        "seed": seed,
        "method": method,
        "metric": metric,
        "value": str(value),
    }


def full_primary_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for train_dataset in ["MB59", "AOMIC", "IXI"]:
        for test_dataset in ["IXI", "MB42", "AOMIC"]:
            for metric in ["Dice", "NSD", "Dice_small", "NSD_small"]:
                for subject_index, base_value in enumerate([0.70, 0.80, 0.90], start=1):
                    subject_id = f"s{subject_index}"
                    wass_delta = 0.01 * subject_index
                    twce_delta = 0.02 * subject_index
                    rows.append(metric_row(subject_id, "L_seg", base_value, train_dataset, test_dataset, metric))
                    rows.append(
                        metric_row(subject_id, "L_wass+seg", base_value + wass_delta, train_dataset, test_dataset, metric)
                    )
                    rows.append(
                        metric_row(subject_id, "L_twce+seg", base_value + twce_delta, train_dataset, test_dataset, metric)
                    )
    return rows


def full_repeated_seed_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for seed, seed_offset in [("0", 0.0), ("1", 0.001)]:
        for row in full_primary_rows():
            repeated_row = dict(row)
            repeated_row["seed"] = seed
            repeated_row["value"] = str(float(repeated_row["value"]) + seed_offset)
            rows.append(repeated_row)
    return rows


def test_paired_values_requires_identical_subjects(tmp_path):
    csv_path = tmp_path / "metrics.csv"
    write_subject_csv(
        csv_path,
        [
            metric_row("s1", "L_seg", 0.80),
            metric_row("s2", "L_wass+seg", 0.84),
        ],
    )
    rows = load_subject_metrics(csv_path)
    with pytest.raises(ValueError, match="subject mismatch"):
        paired_values(rows, "MB59", "IXI", "single", "Dice", "L_wass+seg", "L_seg")


def test_holm_adjustment_is_monotonic():
    adjusted = holm_adjust([0.001, 0.02, 0.03, 0.20])
    assert adjusted == pytest.approx([0.004, 0.06, 0.06, 0.20])


def test_significance_marker_uses_adjusted_p_value():
    assert significance_marker(0.0009) == "***"
    assert significance_marker(0.009) == "**"
    assert significance_marker(0.04) == "*"
    assert significance_marker(0.06) == ""


def test_paired_sample_rows_include_holm_adjustment(tmp_path):
    csv_path = tmp_path / "metrics.csv"
    write_subject_csv(csv_path, full_primary_rows())
    rows = generate_test_rows(load_subject_metrics(csv_path), "single")

    assert len(rows) == 72
    first = rows[0]
    assert first["comparison"] == "L_wass+seg vs L_seg"
    assert first["train_dataset"] == "MB59"
    assert first["test_dataset"] == TEST_DATASETS[0]
    assert first["metric"] == "Dice"
    assert first["n_subjects"] == "3"
    assert float(first["mean_difference"]) == pytest.approx(0.02)
    assert float(first["median_difference"]) == pytest.approx(0.02)
    assert first["correction_family_size"] == "72"
    assert first["p_value_raw"] != ""
    assert first["p_value_holm"] != ""


def test_paired_sample_rows_use_subject_and_seed_pairs(tmp_path):
    csv_path = tmp_path / "metrics.csv"
    write_subject_csv(csv_path, full_repeated_seed_rows())
    rows = generate_test_rows(load_subject_metrics(csv_path), "all")

    assert len(rows) == 72
    first = rows[0]
    assert first["comparison"] == "L_wass+seg vs L_seg"
    assert first["n_subjects"] == "6"
    assert float(first["mean_difference"]) == pytest.approx(0.02)
