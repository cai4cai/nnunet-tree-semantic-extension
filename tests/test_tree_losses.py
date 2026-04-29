import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]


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


def _install_nnunet_shims():
    # Build minimal package tree needed by extension imports.
    package_names = [
        "nnunetv2",
        "nnunetv2.training",
        "nnunetv2.training.hierarchy",
        "nnunetv2.training.hierarchy.utils",
        "nnunetv2.training.loss",
        "nnunetv2.utilities",
    ]
    for name in package_names:
        _ensure_package(name)

    utils_mod = _load_module(
        "nnunetv2.training.hierarchy.utils.utils",
        REPO_ROOT / "hierarchy" / "utils" / "utils.py",
    )

    dice_mod = types.ModuleType("nnunetv2.training.loss.dice")

    class SoftDiceLoss:
        def __init__(self, smooth=1e-5, **kwargs):
            self.smooth = smooth

    class MemoryEfficientSoftDiceLoss:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, net_output, target_dice, loss_mask=None):
            return torch.tensor(0.25, device=net_output.device)

    dice_mod.SoftDiceLoss = SoftDiceLoss
    dice_mod.MemoryEfficientSoftDiceLoss = MemoryEfficientSoftDiceLoss
    sys.modules["nnunetv2.training.loss.dice"] = dice_mod

    helpers_mod = types.ModuleType("nnunetv2.utilities.helpers")

    def softmax_helper_dim1(x):
        return torch.softmax(x, dim=1)

    helpers_mod.softmax_helper_dim1 = softmax_helper_dim1
    sys.modules["nnunetv2.utilities.helpers"] = helpers_mod

    return utils_mod


@pytest.fixture(scope="session")
def extension_modules():
    _install_nnunet_shims()

    treesemantic = _load_module(
        "extension_treesemantic",
        REPO_ROOT / "training" / "loss" / "treesemantic.py",
    )
    treewasserstein = _load_module(
        "extension_treewasserstein",
        REPO_ROOT / "training" / "loss" / "treewasserstein.py",
    )
    return treesemantic, treewasserstein


def test_treeweighted_cross_entropy_matches_manual_value(extension_modules):
    treesemantic, _ = extension_modules
    loss_fn = treesemantic.TreeWeightedCrossEntropyLoss(
        edge_list=[(2, 0, 0.5), (2, 1, 0.5)],
        root_index=2,
    )

    device = loss_fn.device
    logits = torch.tensor([[[[[0.0]]], [[[2.0]]]]], dtype=torch.float32, device=device)
    target = torch.tensor([[[[[1.0]]]]], dtype=torch.float32, device=device)

    loss = loss_fn(logits, target)

    p_class1 = torch.softmax(torch.tensor([0.0, 2.0], device=device), dim=0)[1].item()
    expected = -0.5 * math.log(p_class1 + 1e-6)
    assert torch.isclose(loss, torch.tensor(expected, device=device), atol=1e-6)


def test_treeweighted_cross_entropy_includes_ancestor_node_weights(extension_modules):
    treesemantic, _ = extension_modules
    edge_list = [
        (6, 4, 0.25),
        (6, 5, 0.75),
        (4, 0, 1.5),
        (4, 1, 0.5),
        (5, 2, 2.0),
        (5, 3, 3.0),
    ]
    loss_fn = treesemantic.TreeWeightedCrossEntropyLoss(
        edge_list=edge_list,
        root_index=6,
    )

    device = loss_fn.device
    logits = torch.tensor(
        [[[[[0.0]]], [[[1.0]]], [[[2.0]]], [[[3.0]]]]],
        dtype=torch.float32,
        device=device,
    )
    target = torch.tensor([[[[[2.0]]]]], dtype=torch.float32, device=device)

    loss = loss_fn(logits, target)

    probs = torch.softmax(logits[:, :, 0, 0, 0], dim=1)[0]
    expected = (
        -2.0 * torch.log(probs[2] + 1e-6)
        -0.75 * torch.log(probs[2] + probs[3] + 1e-6)
        -torch.log(probs.sum() + 1e-6)
    )
    assert torch.isclose(loss, expected, atol=1e-6)


def test_treeweighted_ce_plus_dice_combines_terms(extension_modules):
    treesemantic, _ = extension_modules
    loss_fn = treesemantic.TreeWeighted_CE_plus_Dice_loss(
        dice_kwargs={"smooth": 1e-5},
        ce_kwargs={},
        weight_ce=0.5,
        weight_dice=0.5,
        edge_list=[(2, 0, 0.5), (2, 1, 0.5)],
        root_index=2,
    )

    device = loss_fn.ce.device
    logits = torch.tensor([[[[[0.0]]], [[[2.0]]]]], dtype=torch.float32, device=device)
    target = torch.tensor([[[[[1.0]]]]], dtype=torch.float32, device=device)

    ce_only = treesemantic.TreeWeightedCrossEntropyLoss(
        edge_list=[(2, 0, 0.5), (2, 1, 0.5)],
        root_index=2,
    )(logits, target)

    loss = loss_fn(logits, target)
    expected = 0.5 * ce_only + 0.5 * torch.tensor(0.25, device=device)
    assert torch.isclose(loss, expected, atol=1e-6)


def test_wasserstein_ground_distance_matrix_is_symmetric(extension_modules):
    _, treewasserstein = extension_modules
    edges = [
        (6, 4, 1.0),
        (6, 5, 1.0),
        (4, 0, 1.0),
        (4, 1, 1.0),
        (5, 2, 1.0),
        (5, 3, 1.0),
    ]

    loss_fn = treewasserstein.WassersteinBasedLoss(
        edges=edges,
        root_node=6,
        device="cpu",
        alpha=0.0,
        beta=1.0,
        base_loss=torch.nn.MSELoss(),
    )

    M = loss_fn.M
    assert M.shape == (4, 4)
    assert torch.allclose(M, M.T)
    assert M[0, 1].item() == pytest.approx(2.0)
    assert M[0, 2].item() == pytest.approx(4.0)
    assert M[1, 3].item() == pytest.approx(4.0)


def test_wasserstein_forward_respects_alpha_beta(extension_modules):
    _, treewasserstein = extension_modules
    edges = [
        (6, 4, 1.0),
        (6, 5, 1.0),
        (4, 0, 1.0),
        (4, 1, 1.0),
        (5, 2, 1.0),
        (5, 3, 1.0),
    ]

    class ConstantBaseLoss(torch.nn.Module):
        def forward(self, prob1, prob2):
            return torch.tensor(2.0)

    loss_fn = treewasserstein.WassersteinBasedLoss(
        edges=edges,
        root_node=6,
        device="cpu",
        alpha=0.5,
        beta=0.25,
        base_loss=ConstantBaseLoss(),
    )

    prob1 = torch.tensor([[[[[0.0]]], [[[0.0]]], [[[0.0]]], [[[10.0]]]]], dtype=torch.float32)
    prob2 = torch.tensor([[[[[1.0]]]]], dtype=torch.float32)

    loss = loss_fn(prob1, prob2)
    one_hot = torch.zeros_like(prob2).expand(-1, prob1.shape[1], -1, -1, -1).clone().scatter_(1, prob2.long(), 1.0)
    expected = 0.5 * torch.tensor(2.0) + 0.25 * loss_fn.wasserstein_distance(prob1.softmax(dim=1), one_hot)
    assert torch.isclose(loss, expected, atol=1e-6)


def test_wasserstein_distance_ignores_background_target(extension_modules):
    _, treewasserstein = extension_modules
    edges = [
        (6, 4, 1.0),
        (6, 5, 1.0),
        (4, 0, 1.0),
        (4, 1, 1.0),
        (5, 2, 1.0),
        (5, 3, 1.0),
    ]
    loss_fn = treewasserstein.WassersteinBasedLoss(
        edges=edges,
        root_node=6,
        device="cpu",
        alpha=0.0,
        beta=1.0,
    )

    probs = torch.tensor(
        [[[[[0.0]]], [[[0.0]]], [[[0.0]]], [[[1.0]]]]],
        dtype=torch.float32,
    )
    background_target = torch.tensor(
        [[[[[1.0]]], [[[0.0]]], [[[0.0]]], [[[0.0]]]]],
        dtype=torch.float32,
    )

    assert torch.isclose(
        loss_fn.wasserstein_distance(probs, background_target),
        torch.tensor(0.0),
        atol=1e-6,
    )


def test_wasserstein_example_calling_case(extension_modules):
    _, treewasserstein = extension_modules

    probs1_img = torch.tensor([0.5, 0.3, 0.1, 0.1], dtype=torch.float32).unsqueeze(0).unsqueeze(2).unsqueeze(3).unsqueeze(4).expand(1, 4, 1, 1, 1)
    probs2_img = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32).unsqueeze(0).unsqueeze(2).unsqueeze(3).unsqueeze(4).expand(1, 4, 1, 1, 1)

    edges = [
        [6, 4, 0.0],
        [6, 5, 0.0],
        [4, 0, 0.0],
        [4, 1, 0.0],
        [5, 2, 0.0],
        [5, 3, 0.0],
    ]
    edges = treewasserstein.assign_weight_to_level(edges, 1, 6, level=0)

    treewass = treewasserstein.WassersteinBasedLoss(edges, 6, 'cpu', alpha=0, beta=1)
    dist = treewass.wasserstein_distance(probs1_img, probs2_img)

    # Matches the module's __main__ demo structure and expected weighted distance.
    assert torch.isclose(dist, torch.tensor(0.6), atol=1e-6)
