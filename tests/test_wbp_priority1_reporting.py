import importlib.util
import sys
from pathlib import Path

import pytest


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


def test_priority1_method_labels_are_available_without_changing_defaults():
    metrics = _load_metrics_module()

    assert metrics.METHOD_LABELS[GWDL_TRAINER] == "L_gwdl+ce"
    assert metrics.METHOD_LABELS[HXE_TRAINER] == "L_hxe+seg"

    assert GWDL_TRAINER not in metrics.TRAINER_ORDER
    assert HXE_TRAINER not in metrics.TRAINER_ORDER


def test_priority1_trainers_are_explicit_opt_in_order():
    metrics = _load_metrics_module()

    assert metrics.PRIORITY1_TRAINER_ORDER == [
        GWDL_TRAINER,
        HXE_TRAINER,
    ]


def test_priority1_trainers_can_be_selected_without_entering_default_order():
    metrics = _load_metrics_module()

    assert metrics.selected_trainer_order(None) == metrics.TRAINER_ORDER
    assert metrics.selected_trainer_order({HXE_TRAINER}) == [HXE_TRAINER]
    assert metrics.selected_trainer_order({GWDL_TRAINER, HXE_TRAINER}) == [
        GWDL_TRAINER,
        HXE_TRAINER,
    ]


def test_all_unknown_trainer_filter_raises_clear_error():
    metrics = _load_metrics_module()

    with pytest.raises(ValueError) as exc_info:
        metrics.selected_trainer_order({"TypoTrainer"})

    message = str(exc_info.value)
    assert "unknown trainers" in message
    assert "TypoTrainer" in message
    assert GWDL_TRAINER in message
    assert HXE_TRAINER in message


def test_mixed_known_and_unknown_trainer_filter_raises_clear_error():
    metrics = _load_metrics_module()

    with pytest.raises(ValueError) as exc_info:
        metrics.selected_trainer_order({HXE_TRAINER, "TypoTrainer"})

    message = str(exc_info.value)
    assert "TypoTrainer" in message
    assert HXE_TRAINER in message


def test_known_priority1_trainer_filter_returns_requested_trainer():
    metrics = _load_metrics_module()

    assert metrics.selected_trainer_order({HXE_TRAINER}) == [HXE_TRAINER]


def test_trainers_help_mentions_priority1_opt_in(monkeypatch, capsys):
    metrics = _load_metrics_module()
    monkeypatch.setattr("sys.argv", ["generate_wbp_subject_metrics.py", "--help"])

    with pytest.raises(SystemExit) as exc_info:
        metrics.parse_args()

    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "Priority 1" in help_text
    assert GWDL_TRAINER in help_text
    assert HXE_TRAINER in help_text
