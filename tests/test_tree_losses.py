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


@pytest.fixture(scope="session")
def hierarchical_ce_module():
    _install_nnunet_shims()
    return _load_module(
        "extension_hierarchical_ce",
        REPO_ROOT / "training" / "loss" / "hierarchical_ce.py",
    )


def _hxe_edges():
    return [
        (6, 4, 1.0),
        (6, 5, 1.0),
        (4, 0, 1.0),
        (4, 1, 1.0),
        (5, 2, 1.0),
        (5, 3, 1.0),
    ]


def test_hxe_leaf_paths_extract_root_to_leaf_paths(hierarchical_ce_module):
    paths = hierarchical_ce_module.leaf_paths(_hxe_edges(), root_node=6)

    assert paths == {
        0: (6, 4, 0),
        1: (6, 4, 1),
        2: (6, 5, 2),
        3: (6, 5, 3),
    }


def test_hxe_sibling_groups_extract_reachable_child_groups(hierarchical_ce_module):
    groups = hierarchical_ce_module.sibling_groups(_hxe_edges(), root_node=6)

    assert groups == {
        6: (4, 5),
        4: (0, 1),
        5: (2, 3),
    }


def test_hxe_matches_manual_sibling_conditional_probabilities(hierarchical_ce_module):
    loss_fn = hierarchical_ce_module.HierarchicalCrossEntropyLoss(
        edge_list=_hxe_edges(),
        root_node=6,
        alpha=0.5,
        reduction="mean",
    )
    probs = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)
    logits = torch.log(probs).reshape(1, 4, 1, 1, 1)
    target = torch.tensor([[[[[2]]]]], dtype=torch.long)

    loss = loss_fn(logits, target)

    expected = -torch.log(torch.tensor(0.7)) - 0.5 * torch.log(torch.tensor(0.3 / 0.7))
    assert torch.isclose(loss, expected, atol=1e-6)


def test_hxe_adds_eps_inside_log_without_clamping_conditional_probability(hierarchical_ce_module):
    eps = 1e-3
    loss_fn = hierarchical_ce_module.HierarchicalCrossEntropyLoss(
        edge_list=[(2, 0, 1.0), (2, 1, 1.0)],
        root_node=2,
        eps=eps,
        reduction="mean",
    )
    probs = torch.tensor([eps / 2, 1.0 - eps / 2], dtype=torch.float32)
    logits = torch.log(probs).reshape(1, 2, 1, 1, 1)
    target = torch.tensor([[[[[0]]]]], dtype=torch.long)

    loss = loss_fn(logits, target)

    expected = -torch.log(probs[0] + eps)
    clamped = -torch.log(torch.tensor(eps))
    assert torch.isclose(loss, expected, atol=1e-6)
    assert not torch.isclose(loss, clamped, atol=1e-6)


def test_hxe_treats_background_as_normal_leaf_by_default(hierarchical_ce_module):
    loss_fn = hierarchical_ce_module.HierarchicalCrossEntropyLoss(
        edge_list=_hxe_edges(),
        root_node=6,
        alpha=0.5,
        reduction="mean",
    )
    probs = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)
    logits = torch.log(probs).reshape(1, 4, 1, 1, 1)
    target = torch.tensor([[[[[0]]]]], dtype=torch.long)

    loss = loss_fn(logits, target)

    expected = -torch.log(torch.tensor(0.3)) - 0.5 * torch.log(torch.tensor(0.1 / 0.3))
    assert torch.isclose(loss, expected, atol=1e-6)


def test_hxe_uses_explicit_edge_weights_and_class_order(hierarchical_ce_module):
    loss_fn = hierarchical_ce_module.HierarchicalCrossEntropyLoss(
        edge_list=_hxe_edges(),
        root_node=6,
        id_classes=[2, 1, 3, 0],
        edge_weights={
            (6, 4): 1.0,
            (6, 5): 2.0,
            (4, 0): 1.0,
            (4, 1): 1.0,
            (5, 2): 3.0,
            (5, 3): 1.0,
        },
        reduction="mean",
    )
    probs_by_channel = torch.tensor([0.3, 0.2, 0.4, 0.1], dtype=torch.float32)
    logits = torch.log(probs_by_channel).reshape(1, 4, 1, 1, 1)
    target = torch.tensor([[[[[2]]]]], dtype=torch.long)

    loss = loss_fn(logits, target)

    expected = -2.0 * torch.log(torch.tensor(0.7)) - 3.0 * torch.log(torch.tensor(0.3 / 0.7))
    assert torch.isclose(loss, expected, atol=1e-6)


def test_hxe_differs_from_treeweighted_all_node_ce(extension_modules, hierarchical_ce_module):
    treesemantic, _ = extension_modules
    edge_list = _hxe_edges()
    hxe = hierarchical_ce_module.HierarchicalCrossEntropyLoss(
        edge_list=edge_list,
        root_node=6,
        alpha=0.5,
        reduction="mean",
    )
    twce = treesemantic.TreeWeightedCrossEntropyLoss(
        edge_list=edge_list,
        root_index=6,
    )
    device = twce.device
    probs = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32, device=device)
    logits = torch.log(probs).reshape(1, 4, 1, 1, 1)
    target = torch.tensor([[[[[2]]]]], dtype=torch.float32, device=device)

    hxe_loss = hxe(logits, target.long())
    twce_loss = twce(logits, target)

    assert not torch.isclose(hxe_loss, twce_loss, atol=1e-6)


def test_hxe_supports_dense_3d_targets_and_reductions(hierarchical_ce_module):
    none_loss_fn = hierarchical_ce_module.HierarchicalCrossEntropyLoss(
        edge_list=_hxe_edges(),
        root_node=6,
        reduction="none",
    )
    mean_loss_fn = hierarchical_ce_module.HierarchicalCrossEntropyLoss(
        edge_list=_hxe_edges(),
        root_node=6,
        reduction="mean",
    )
    sum_loss_fn = hierarchical_ce_module.HierarchicalCrossEntropyLoss(
        edge_list=_hxe_edges(),
        root_node=6,
        reduction="sum",
    )
    logits = torch.linspace(-2.0, 2.0, steps=2 * 4 * 2 * 3 * 4).reshape(2, 4, 2, 3, 4)
    target = (torch.arange(2 * 2 * 3 * 4).reshape(2, 1, 2, 3, 4) % 4).long()

    per_voxel_loss = none_loss_fn(logits, target)
    mean_loss = mean_loss_fn(logits, target)
    sum_loss = sum_loss_fn(logits, target[:, 0])

    assert per_voxel_loss.shape == (2, 2, 3, 4)
    assert torch.isfinite(per_voxel_loss).all()
    assert torch.isclose(mean_loss, per_voxel_loss.mean(), atol=1e-6)
    assert torch.isclose(sum_loss, per_voxel_loss.sum(), atol=1e-6)


def test_hxe_accumulates_half_precision_logits_in_float(hierarchical_ce_module):
    loss_fn = hierarchical_ce_module.HierarchicalCrossEntropyLoss(
        edge_list=_hxe_edges(),
        root_node=6,
        reduction="none",
    )
    logits = torch.linspace(-2.0, 2.0, steps=4 * 2, dtype=torch.float16).reshape(1, 4, 1, 1, 2)
    target = torch.tensor([[[[[0, 3]]]]], dtype=torch.long)

    loss = loss_fn(logits, target)

    assert loss.dtype == torch.float32
    assert loss.shape == (1, 1, 1, 2)
    assert torch.isfinite(loss).all()


def test_hxe_ignore_label_excludes_voxels_from_mean(hierarchical_ce_module):
    loss_fn = hierarchical_ce_module.HierarchicalCrossEntropyLoss(
        edge_list=_hxe_edges(),
        root_node=6,
        ignore_label=99,
        reduction="mean",
    )
    probs = torch.tensor(
        [
            [0.1, 0.9],
            [0.2, 0.05],
            [0.3, 0.03],
            [0.4, 0.02],
        ],
        dtype=torch.float32,
    )
    logits = torch.log(probs).reshape(1, 4, 1, 1, 2)
    target = torch.tensor([[[[[2, 99]]]]], dtype=torch.long)

    loss = loss_fn(logits, target)

    expected = hierarchical_ce_module.HierarchicalCrossEntropyLoss(
        edge_list=_hxe_edges(),
        root_node=6,
        reduction="mean",
    )(logits[..., :1], target[..., :1])
    assert torch.isclose(loss, expected, atol=1e-6)


def test_hxe_all_ignored_target_returns_differentiable_zero_for_reductions(hierarchical_ce_module):
    logits = torch.randn(1, 4, 1, 1, 2, requires_grad=True)
    target = torch.full((1, 1, 1, 1, 2), 99, dtype=torch.long)

    for reduction in ("mean", "sum"):
        loss_fn = hierarchical_ce_module.HierarchicalCrossEntropyLoss(
            edge_list=_hxe_edges(),
            root_node=6,
            ignore_label=99,
            reduction=reduction,
        )

        loss = loss_fn(logits, target)

        assert loss.requires_grad
        assert loss.item() == pytest.approx(0.0)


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


def _gwdl_edges():
    return [
        (6, 4, 1.0),
        (6, 5, 1.0),
        (4, 1, 1.0),
        (4, 2, 1.0),
        (5, 0, 1.0),
        (5, 3, 1.0),
    ]


def test_generalized_wasserstein_dice_perfect_prediction_near_zero(extension_modules):
    _, treewasserstein = extension_modules
    loss_fn = treewasserstein.GeneralizedWassersteinDiceLoss(
        edges=_gwdl_edges(),
        root_node=6,
        reduction="mean",
    )

    target = torch.tensor([[[[[0, 1]], [[2, 3]]]]], dtype=torch.long)
    logits = torch.full((1, 4, 2, 1, 2), -40.0)
    logits.scatter_(1, target, 40.0)

    loss = loss_fn(logits, target)

    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_generalized_wasserstein_dice_penalizes_siblings_less_than_distant_classes(extension_modules):
    _, treewasserstein = extension_modules
    loss_fn = treewasserstein.GeneralizedWassersteinDiceLoss(
        edges=_gwdl_edges(),
        root_node=6,
        reduction="mean",
    )
    target = torch.tensor([[[[[1]]]]], dtype=torch.long)

    sibling_logits = torch.tensor([[[[[-40.0]]], [[[-40.0]]], [[[40.0]]], [[[-40.0]]]]])
    distant_logits = torch.tensor([[[[[-40.0]]], [[[-40.0]]], [[[-40.0]]], [[[40.0]]]]])

    sibling_loss = loss_fn(sibling_logits, target)
    distant_loss = loss_fn(distant_logits, target)

    assert sibling_loss < distant_loss


def test_generalized_wasserstein_dice_handles_background_with_zero_alpha(extension_modules):
    _, treewasserstein = extension_modules
    loss_fn = treewasserstein.GeneralizedWassersteinDiceLoss(
        edges=_gwdl_edges(),
        root_node=6,
        reduction="mean",
    )
    target = torch.zeros((1, 1, 1, 1, 1), dtype=torch.long)

    background_logits = torch.tensor([[[[[40.0]]], [[[-40.0]]], [[[-40.0]]], [[[-40.0]]]]])
    foreground_logits = torch.tensor([[[[[-40.0]]], [[[40.0]]], [[[-40.0]]], [[[-40.0]]]]])

    assert loss_fn.alpha[0].item() == pytest.approx(0.0)
    assert loss_fn(background_logits, target).item() == pytest.approx(0.0, abs=1e-6)
    assert loss_fn(foreground_logits, target).item() == pytest.approx(1.0, abs=1e-4)


def test_generalized_wasserstein_dice_half_precision_large_patch_stays_finite(extension_modules):
    _, treewasserstein = extension_modules
    loss_fn = treewasserstein.GeneralizedWassersteinDiceLoss(
        edges=_gwdl_edges(),
        root_node=6,
        reduction="mean",
    )
    logits = torch.zeros((1, 4, 64, 56, 56), dtype=torch.float16)
    target = torch.ones((1, 1, 64, 56, 56), dtype=torch.long)

    loss = loss_fn(logits, target)

    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)


def test_generalized_wasserstein_dice_matches_soft_prediction_formula(extension_modules):
    _, treewasserstein = extension_modules
    dist_matrix = torch.tensor(
        [
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 0.5],
            [1.0, 0.5, 0.0],
        ],
        dtype=torch.float32,
    )
    loss_fn = treewasserstein.GeneralizedWassersteinDiceLoss(
        dist_matrix=dist_matrix,
        smooth_nr=0.0,
        smooth_dr=0.0,
        reduction="mean",
    )
    probs = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float32)
    logits = torch.log(probs).reshape(1, 3, 1, 1, 1)
    target = torch.tensor([[[[[1]]]]], dtype=torch.long)

    wasserstein_map = 0.2 * 1.0 + 0.3 * 0.0 + 0.5 * 0.5
    true_pos = 1.0 - wasserstein_map
    expected = 1.0 - (2.0 * true_pos) / (2.0 * true_pos + wasserstein_map)

    assert loss_fn(logits, target).item() == pytest.approx(expected, abs=1e-6)


def test_generalized_wasserstein_dice_rejects_invalid_distance_matrix(extension_modules):
    _, treewasserstein = extension_modules

    with pytest.raises(ValueError, match="square"):
        treewasserstein.GeneralizedWassersteinDiceLoss(
            dist_matrix=torch.tensor([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0]])
        )

    with pytest.raises(ValueError, match="negative"):
        treewasserstein.GeneralizedWassersteinDiceLoss(
            dist_matrix=torch.tensor([[0.0, -1.0], [1.0, 0.0]])
        )

    with pytest.raises(ValueError, match="finite"):
        treewasserstein.GeneralizedWassersteinDiceLoss(
            dist_matrix=torch.tensor([[0.0, float("inf")], [1.0, 0.0]])
        )

    with pytest.raises(ValueError, match="finite"):
        treewasserstein.GeneralizedWassersteinDiceLoss(
            dist_matrix=torch.tensor([[0.0, float("nan")], [1.0, 0.0]])
        )

    with pytest.raises(ValueError, match="diagonal"):
        treewasserstein.GeneralizedWassersteinDiceLoss(
            dist_matrix=torch.tensor([[0.1, 1.0], [1.0, 0.0]])
        )


def test_generalized_wasserstein_dice_supports_dense_3d_targets_and_reductions(extension_modules):
    _, treewasserstein = extension_modules
    dist_matrix = torch.tensor(
        [
            [0.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 0.5, 1.0],
            [1.0, 0.5, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    none_loss_fn = treewasserstein.GeneralizedWassersteinDiceLoss(
        dist_matrix=dist_matrix,
        reduction="none",
    )
    mean_loss_fn = treewasserstein.GeneralizedWassersteinDiceLoss(
        dist_matrix=dist_matrix,
        reduction="mean",
    )
    sum_loss_fn = treewasserstein.GeneralizedWassersteinDiceLoss(
        dist_matrix=dist_matrix,
        reduction="sum",
    )

    logits = torch.linspace(-2.0, 2.0, steps=2 * 4 * 2 * 3 * 4).reshape(2, 4, 2, 3, 4)
    target = (torch.arange(2 * 2 * 3 * 4).reshape(2, 1, 2, 3, 4) % 4).long()

    per_batch_loss = none_loss_fn(logits, target)
    mean_loss = mean_loss_fn(logits, target)
    sum_loss = sum_loss_fn(logits, target[:, 0])

    assert per_batch_loss.shape == (2,)
    assert torch.isfinite(per_batch_loss).all()
    assert torch.isclose(mean_loss, per_batch_loss.mean(), atol=1e-6)
    assert torch.isclose(sum_loss, per_batch_loss.sum(), atol=1e-6)


def test_generalized_wasserstein_dice_uses_explicit_hierarchy_class_order(extension_modules):
    _, treewasserstein = extension_modules
    loss_fn = treewasserstein.GeneralizedWassersteinDiceLoss(
        edges=_gwdl_edges(),
        root_node=6,
        id_classes=[2, 1, 3, 0],
        reduction="mean",
    )

    assert loss_fn.id_classes == [2, 1, 3, 0]
    assert loss_fn.M[0, 1].item() == pytest.approx(0.5)
    assert loss_fn.M[0, 2].item() == pytest.approx(1.0)

    target = torch.tensor([[[[[1]]]]], dtype=torch.long)
    sibling_logits = torch.tensor([[[[[40.0]]], [[[-40.0]]], [[[-40.0]]], [[[-40.0]]]]])
    distant_logits = torch.tensor([[[[[-40.0]]], [[[-40.0]]], [[[40.0]]], [[[-40.0]]]]])

    assert loss_fn(sibling_logits, target) < loss_fn(distant_logits, target)
