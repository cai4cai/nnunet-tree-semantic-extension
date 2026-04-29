import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINER_MODULE = (
    "nnunetv2.training.nnUNetTrainer.network_training."
    "nnUNetTrainerGeneralizedWassersteinDiceLoss"
)


def _load_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _ensure_package(name: str):
    if name not in sys.modules:
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module


def _install_trainer_shims():
    package_names = [
        "nnunetv2",
        "nnunetv2.training",
        "nnunetv2.training.hierarchy",
        "nnunetv2.training.hierarchy.utils",
        "nnunetv2.training.loss",
        "nnunetv2.training.nnUNetTrainer",
        "nnunetv2.training.nnUNetTrainer.network_training",
        "nnunetv2.training.nnUNetTrainer.variants",
        "nnunetv2.training.nnUNetTrainer.variants.data_augmentation",
    ]
    for name in package_names:
        _ensure_package(name)

    _load_module(
        "nnunetv2.training.hierarchy.utils.utils",
        REPO_ROOT / "hierarchy" / "utils" / "utils.py",
    )
    _load_module(
        "nnunetv2.training.hierarchy.config",
        REPO_ROOT / "hierarchy" / "config.py",
    )
    _load_module(
        "nnunetv2.training.loss.treewasserstein",
        REPO_ROOT / "training" / "loss" / "treewasserstein.py",
    )

    compound_mod = types.ModuleType("nnunetv2.training.loss.compound_losses")

    class DC_and_BCE_loss(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.args = args
            self.kwargs = kwargs

        def forward(self, net_output, target):
            return torch.tensor(0.0, device=net_output.device)

    class DC_and_CE_loss(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.args = args
            self.kwargs = kwargs

        def forward(self, net_output, target):
            return torch.tensor(0.0, device=net_output.device)

    compound_mod.DC_and_BCE_loss = DC_and_BCE_loss
    compound_mod.DC_and_CE_loss = DC_and_CE_loss
    sys.modules["nnunetv2.training.loss.compound_losses"] = compound_mod

    deep_supervision_mod = types.ModuleType("nnunetv2.training.loss.deep_supervision")

    class DeepSupervisionWrapper(torch.nn.Module):
        def __init__(self, loss, weights):
            super().__init__()
            self.loss = loss
            self.weights = weights

        def forward(self, *args, **kwargs):
            return self.loss(*args, **kwargs)

    deep_supervision_mod.DeepSupervisionWrapper = DeepSupervisionWrapper
    sys.modules["nnunetv2.training.loss.deep_supervision"] = deep_supervision_mod

    dice_mod = types.ModuleType("nnunetv2.training.loss.dice")

    class MemoryEfficientSoftDiceLoss:
        pass

    dice_mod.MemoryEfficientSoftDiceLoss = MemoryEfficientSoftDiceLoss
    sys.modules["nnunetv2.training.loss.dice"] = dice_mod

    trainer_mod = types.ModuleType("nnunetv2.training.nnUNetTrainer.nnUNetTrainer")

    class nnUNetTrainer:
        pass

    trainer_mod.nnUNetTrainer = nnUNetTrainer
    sys.modules["nnunetv2.training.nnUNetTrainer.nnUNetTrainer"] = trainer_mod

    no_mirroring_mod = types.ModuleType(
        "nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring"
    )

    class nnUNetTrainerNoMirroring:
        pass

    no_mirroring_mod.nnUNetTrainerNoMirroring = nnUNetTrainerNoMirroring
    sys.modules[
        "nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring"
    ] = no_mirroring_mod

    return compound_mod, deep_supervision_mod


@pytest.fixture()
def trainer_module():
    _install_trainer_shims()
    return _load_module(
        TRAINER_MODULE,
        REPO_ROOT
        / "training"
        / "nnUNetTrainer"
        / "network_training"
        / "nnUNetTrainerGeneralizedWassersteinDiceLoss.py",
    )


def test_gwdl_trainer_imports_expected_classes(trainer_module):
    assert hasattr(trainer_module, "GWDL_and_CE_loss")
    assert hasattr(trainer_module, "nnUNetTrainerGeneralizedWassersteinDiceLoss")
    assert hasattr(
        trainer_module,
        "nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring",
    )
    assert issubclass(
        trainer_module.nnUNetTrainerGeneralizedWassersteinDiceLossNoMirroring,
        trainer_module.nnUNetTrainerGeneralizedWassersteinDiceLoss,
    )
    assert issubclass(
        trainer_module.nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring,
        trainer_module.nnUNetTrainerGeneralizedWassersteinDiceLoss,
    )


def test_gwdl_and_ce_loss_combines_terms(trainer_module):
    class ConstantGWDL(torch.nn.Module):
        def forward(self, net_output, target):
            return torch.tensor(0.25, device=net_output.device)

    loss_fn = trainer_module.GWDL_and_CE_loss(
        gwdl_loss=ConstantGWDL(),
        ce_loss=torch.nn.CrossEntropyLoss(),
    )
    logits = torch.tensor([[[[[0.0]]], [[[2.0]]]]], dtype=torch.float32)
    target = torch.tensor([[[[[1]]]]], dtype=torch.long)

    loss = loss_fn(logits, target)
    expected = torch.nn.CrossEntropyLoss()(logits, target[:, 0]) + 0.25

    assert torch.isclose(loss, expected, atol=1e-6)


def test_gwdl_trainer_uses_deep_supervised_base_loss_when_hierarchy_missing(
    trainer_module,
    monkeypatch,
    tmp_path,
):
    deep_supervision_mod = sys.modules["nnunetv2.training.loss.deep_supervision"]
    monkeypatch.setenv("nnUNet_raw", str(tmp_path))

    trainer = trainer_module.nnUNetTrainerGeneralizedWassersteinDiceLoss.__new__(
        trainer_module.nnUNetTrainerGeneralizedWassersteinDiceLoss
    )
    trainer.label_manager = types.SimpleNamespace(has_regions=False, ignore_label=None)
    trainer.configuration_manager = types.SimpleNamespace(batch_dice=False)
    trainer.plans_manager = types.SimpleNamespace(dataset_name="Dataset999_missing")
    trainer.is_ddp = False
    trainer.enable_deep_supervision = True
    trainer.device = torch.device("cpu")
    trainer._get_deep_supervision_scales = lambda: [1, 0.5, 0.25]
    trainer._do_i_compile = lambda: False

    loss = trainer._build_loss()

    assert isinstance(loss, deep_supervision_mod.DeepSupervisionWrapper)
    assert loss.weights.tolist() == pytest.approx([2 / 3, 1 / 3, 0])


def test_gwdl_trainer_builds_gwdl_ce_loss_from_hierarchy(
    trainer_module,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("nnUNet_raw", str(tmp_path))
    dataset_dir = tmp_path / "Dataset999_gwdl"
    dataset_dir.mkdir()
    (dataset_dir / "hierarchy.json").write_text(
        json.dumps({"Label mapping": {"background": 0, "lesion": 1}}),
        encoding="utf-8",
    )

    trainer = trainer_module.nnUNetTrainerGeneralizedWassersteinDiceLoss.__new__(
        trainer_module.nnUNetTrainerGeneralizedWassersteinDiceLoss
    )
    trainer.label_manager = types.SimpleNamespace(has_regions=False, ignore_label=None)
    trainer.configuration_manager = types.SimpleNamespace(batch_dice=False)
    trainer.plans_manager = types.SimpleNamespace(dataset_name="Dataset999_gwdl")
    trainer.is_ddp = False
    trainer.enable_deep_supervision = False
    trainer.device = torch.device("cpu")

    loss = trainer._build_loss()

    assert isinstance(loss, trainer_module.GWDL_and_CE_loss)
    assert loss.gwdl.M.shape == (2, 2)
    assert isinstance(loss.ce, torch.nn.CrossEntropyLoss)


@pytest.mark.parametrize(
    "trainer_class_name",
    [
        "nnUNetTrainerGeneralizedWassersteinDiceLoss",
        "nnUNetTrainerGeneralizedWassersteinDiceLossNoMirroring",
        "nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring",
    ],
)
def test_gwdl_no_mirroring_nested_sibling_leaf_distances_are_nonzero(
    trainer_module,
    monkeypatch,
    tmp_path,
    trainer_class_name,
):
    monkeypatch.setenv("nnUNet_raw", str(tmp_path))
    dataset_dir = tmp_path / f"Dataset999_{trainer_class_name}"
    dataset_dir.mkdir()
    (dataset_dir / "hierarchy.json").write_text(
        json.dumps(
            {
                "Label mapping": {
                    "background": 0,
                    "supratentorial": {
                        "left_group": {
                            "left_a": 1,
                            "left_b": 2,
                        },
                        "right_group": {
                            "right_a": 3,
                        },
                    },
                    "infratentorial": {
                        "posterior_group": {
                            "posterior_a": 4,
                        },
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    trainer_cls = getattr(trainer_module, trainer_class_name)
    trainer = trainer_cls.__new__(trainer_cls)
    trainer.label_manager = types.SimpleNamespace(has_regions=False, ignore_label=None)
    trainer.configuration_manager = types.SimpleNamespace(batch_dice=False)
    trainer.plans_manager = types.SimpleNamespace(dataset_name=dataset_dir.name)
    trainer.is_ddp = False
    trainer.enable_deep_supervision = False
    trainer.device = torch.device("cpu")

    loss = trainer._build_loss()

    assert isinstance(loss, trainer_module.GWDL_and_CE_loss)
    assert loss.gwdl.M.shape == (5, 5)
    assert loss.gwdl.M[1, 2].item() > 0
    assert loss.gwdl.M[2, 1].item() > 0
