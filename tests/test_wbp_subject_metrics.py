import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import generate_wbp_subject_metrics as subject_metrics


def test_original_dice_returns_nan_when_ground_truth_absent():
    reference = np.zeros((2, 2, 2), dtype=int)
    prediction = np.ones((2, 2, 2), dtype=int)

    value = subject_metrics.dice_score(reference, prediction, label=1)

    assert math.isnan(value)


def test_original_dice_returns_zero_when_prediction_absent():
    reference = np.ones((2, 2, 2), dtype=int)
    prediction = np.zeros((2, 2, 2), dtype=int)

    value = subject_metrics.dice_score(reference, prediction, label=1)

    assert value == 0.0


def test_original_dice_uses_legacy_epsilon():
    reference = np.array([1, 1, 0, 0])
    prediction = np.array([1, 0, 1, 0])

    value = subject_metrics.dice_score(reference, prediction, label=1)

    assert value == pytest.approx(2 / (4 + 1e-6))


def test_original_nsd_uses_deepmind_surface_distance_with_fixed_spacing(monkeypatch):
    calls = {}

    def fake_compute_surface_distances(reference, prediction, spacing):
        calls["reference"] = reference
        calls["prediction"] = prediction
        calls["spacing"] = spacing
        return {"distances": "sentinel"}

    def fake_compute_surface_dice_at_tolerance(surface_distances, tolerance):
        calls["surface_distances"] = surface_distances
        calls["tolerance"] = tolerance
        return 0.75

    monkeypatch.setattr(subject_metrics, "compute_surface_distances", fake_compute_surface_distances)
    monkeypatch.setattr(
        subject_metrics,
        "compute_surface_dice_at_tolerance",
        fake_compute_surface_dice_at_tolerance,
    )
    reference = np.array([[[1, 0], [0, 0]]])
    prediction = np.array([[[1, 0], [0, 0]]])

    value = subject_metrics.normalised_surface_dice(reference, prediction, label=1, tolerance=3.0)

    assert value == 0.75
    assert calls["spacing"] == [1.5, 1.5, 1.5]
    assert calls["tolerance"] == 3.0
    assert calls["surface_distances"] == {"distances": "sentinel"}


def test_compute_subject_metric_rows_returns_deterministic_subject_and_class_rows(monkeypatch):
    segmentations = {
        "label.nii.gz": (np.array([1, 1, 2, 0]), (1.0,)),
        "prediction.nii.gz": (np.array([1, 2, 2, 0]), (1.0,)),
    }

    def fake_load_segmentation(path):
        return segmentations[path.name]

    monkeypatch.setattr(subject_metrics, "load_segmentation", fake_load_segmentation)
    monkeypatch.setattr(subject_metrics, "compute_surface_distances", lambda reference, prediction, spacing: {})
    monkeypatch.setattr(subject_metrics, "compute_surface_dice_at_tolerance", lambda surface_distances, tolerance: 0.75)

    subject_rows, class_rows = subject_metrics.compute_subject_metric_rows(
        subject_id="case-001",
        label_path=Path("label.nii.gz"),
        prediction_path=Path("prediction.nii.gz"),
        labels={"class-a": 1, "class-b": 2},
        small_classes={"class-b"},
        tolerance=3.0,
    )

    assert subject_rows == [
        ("Dice", pytest.approx(2 / (3 + 1e-6))),
        ("NSD", 0.75),
        ("Dice_small", pytest.approx(2 / (3 + 1e-6))),
        ("NSD_small", 0.75),
    ]
    assert class_rows == [
        ("class-a", "Dice", pytest.approx(2 / (3 + 1e-6))),
        ("class-a", "NSD", 0.75),
        ("class-b", "Dice", pytest.approx(2 / (3 + 1e-6))),
        ("class-b", "NSD", 0.75),
    ]
