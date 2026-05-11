import csv
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_wbp_subject_metrics import output_paths, prediction_dir_from_template
from scripts.merge_wbp_repeated_seed_metrics import merge_repeated_seed_metrics


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def subject_row(seed: str, subject_id: str = "case_001") -> dict[str, str]:
    return {
        "train_dataset": "MB59",
        "test_dataset": "IXI",
        "subject_id": subject_id,
        "seed": seed,
        "method": "L_seg",
        "metric": "Dice",
        "value": "0.8",
    }


def class_row(seed: str, subject_id: str = "case_001") -> dict[str, str]:
    row = subject_row(seed, subject_id)
    row["class_name"] = "Left-vessel"
    return row


def test_seed_label_changes_metric_output_names(tmp_path):
    single_subject, single_class, single_validation = output_paths(tmp_path, "single")
    seed_subject, seed_class, seed_validation = output_paths(tmp_path, "0")

    assert single_subject.name == "wbp_subject_metrics.csv"
    assert single_class.name == "wbp_subject_class_metrics.csv"
    assert single_validation.name == "wbp_subject_metric_validation.csv"
    assert seed_subject.name == "wbp_subject_metrics_seed_0.csv"
    assert seed_class.name == "wbp_subject_class_metrics_seed_0.csv"
    assert seed_validation.name == "wbp_subject_metric_validation_seed_0.csv"


def test_prediction_folder_template_uses_seed_train_and_trainer(tmp_path):
    dataset_dir = tmp_path / "Dataset2154_mind_remap"
    prediction_dir = prediction_dir_from_template(
        dataset_dir=dataset_dir,
        template="labelsTs_predicted_{train_id}_seed_{seed}/{trainer}",
        train_id="2154",
        train_dataset="Dataset2154_mind_remap",
        seed_label="0",
        trainer="nnUNetTrainerBaselineLossNoMirroring",
    )

    assert prediction_dir == dataset_dir / "labelsTs_predicted_2154_seed_0" / "nnUNetTrainerBaselineLossNoMirroring"


def test_prediction_folder_template_rejects_unknown_field(tmp_path):
    with pytest.raises(ValueError, match="unknown prediction folder template field"):
        prediction_dir_from_template(
            dataset_dir=tmp_path,
            template="labelsTs_predicted_{unknown}",
            train_id="2154",
            train_dataset="Dataset2154_mind_remap",
            seed_label="0",
            trainer="nnUNetTrainerBaselineLossNoMirroring",
        )


def test_merge_repeated_seed_metrics_writes_complete_rows(tmp_path):
    subject_fields = ["train_dataset", "test_dataset", "subject_id", "seed", "method", "metric", "value"]
    class_fields = [
        "train_dataset",
        "test_dataset",
        "subject_id",
        "seed",
        "method",
        "class_name",
        "metric",
        "value",
    ]
    for seed in ["0", "1"]:
        write_csv(tmp_path / f"wbp_subject_metrics_seed_{seed}.csv", subject_fields, [subject_row(seed)])
        write_csv(tmp_path / f"wbp_subject_class_metrics_seed_{seed}.csv", class_fields, [class_row(seed)])

    subject_csv, class_csv = merge_repeated_seed_metrics(tmp_path, ["0", "1"])

    subject_rows = read_csv(subject_csv)
    class_rows = read_csv(class_csv)
    assert [row["seed"] for row in subject_rows] == ["0", "1"]
    assert [row["seed"] for row in class_rows] == ["0", "1"]


def test_merge_repeated_seed_metrics_rejects_incomplete_seed(tmp_path):
    subject_fields = ["train_dataset", "test_dataset", "subject_id", "seed", "method", "metric", "value"]
    class_fields = [
        "train_dataset",
        "test_dataset",
        "subject_id",
        "seed",
        "method",
        "class_name",
        "metric",
        "value",
    ]
    write_csv(tmp_path / "wbp_subject_metrics_seed_0.csv", subject_fields, [subject_row("0", "case_001")])
    write_csv(tmp_path / "wbp_subject_metrics_seed_1.csv", subject_fields, [subject_row("1", "case_002")])
    for seed in ["0", "1"]:
        write_csv(tmp_path / f"wbp_subject_class_metrics_seed_{seed}.csv", class_fields, [class_row(seed)])

    with pytest.raises(ValueError, match="incomplete subject metrics"):
        merge_repeated_seed_metrics(tmp_path, ["0", "1"])


def test_merge_repeated_seed_metrics_rejects_wrong_seed_label(tmp_path):
    subject_fields = ["train_dataset", "test_dataset", "subject_id", "seed", "method", "metric", "value"]
    class_fields = [
        "train_dataset",
        "test_dataset",
        "subject_id",
        "seed",
        "method",
        "class_name",
        "metric",
        "value",
    ]
    write_csv(tmp_path / "wbp_subject_metrics_seed_0.csv", subject_fields, [subject_row("single")])
    write_csv(tmp_path / "wbp_subject_metrics_seed_1.csv", subject_fields, [subject_row("1")])
    for seed in ["0", "1"]:
        write_csv(tmp_path / f"wbp_subject_class_metrics_seed_{seed}.csv", class_fields, [class_row(seed)])

    with pytest.raises(ValueError, match="not labeled seed=0"):
        merge_repeated_seed_metrics(tmp_path, ["0", "1"])
