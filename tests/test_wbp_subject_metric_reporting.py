import importlib.util
import sys
from pathlib import Path

import pytest


BASELINE_TRAINER = "nnUNetTrainerBaselineLossNoMirroring"
TWCE_TRAINER = "nnUNetTrainerTreeWeightedCE_plus_DiceLoss_6LevelHierarchy_NoMirroring"
WASS_TRAINER = "nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring"
GWDL_TRAINER = "nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring"
HXE_TRAINER = "nnUNetTrainerHierarchicalCrossEntropyLoss_5LevelHierarchy_NoMirroring"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_metrics_module():
    module_name = "generate_wbp_subject_metrics_for_reporting_tests"
    spec = importlib.util.spec_from_file_location(
        module_name,
        REPO_ROOT / "scripts" / "generate_wbp_subject_metrics.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_reporting_trainers_are_limited_to_baseline_twce_and_wasserstein():
    metrics = _load_metrics_module()

    assert metrics.TRAINER_ORDER == [
        BASELINE_TRAINER,
        TWCE_TRAINER,
        WASS_TRAINER,
    ]
    assert metrics.KNOWN_TRAINER_ORDER == metrics.TRAINER_ORDER
    assert metrics.METHOD_LABELS == {
        BASELINE_TRAINER: "L_seg",
        TWCE_TRAINER: "L_twce+seg",
        WASS_TRAINER: "L_wass+seg",
    }


def test_reporting_order_is_fixed():
    metrics = _load_metrics_module()

    assert metrics.TRAINER_ORDER == [
        BASELINE_TRAINER,
        TWCE_TRAINER,
        WASS_TRAINER,
    ]


def test_help_exposes_simple_metric_generation_args(monkeypatch, capsys):
    metrics = _load_metrics_module()
    monkeypatch.setattr("sys.argv", ["generate_wbp_subject_metrics.py", "--help"])

    with pytest.raises(SystemExit) as exc_info:
        metrics.parse_args()

    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "--nnunet-root" in help_text
    assert "--output-dir" in help_text
    assert "--workers" in help_text
    assert "--metrics" not in help_text
    assert "--trainers" not in help_text
