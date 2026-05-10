# WBP HXE Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the Bertinetto-style hierarchical cross entropy baseline as the reviewer-facing `L_hxe+seg` method for WBP dense segmentation.

**Architecture:** Keep the loss implementation separate from trainer wiring: `training/loss/hierarchical_ce.py` owns tree-path and conditional-probability math, while `training/nnUNetTrainer/network_training/nnUNetTrainerHierarchicalCrossEntropyLoss.py` owns nnU-Net loss construction, deep supervision, fallbacks, and ignore-label handling. The method remains opt-in for reporting until prediction folders exist.

**Tech Stack:** Python, PyTorch, nnU-Net v2, pytest, Bash, WBP `hierarchy.json`, DGX Run:AI, CSV reporting.

---

## Inputs

- Extension repo: `/home/jwang/nnunet-tree-semantic-extension`
- Implementation worktree: `/home/jwang/nnunet-tree-semantic-extension/.worktrees/priority-1-baselines`
- Branch: `priority-1-hierarchical-baselines`
- DGX nnU-Net root: `/nfs/home/jwang/nnunet`
- DGX raw root: `/nfs/home/jwang/nnunet/nnUNet_raw`
- DGX preprocessed root: `/nfs/home/jwang/nnunet/nnUNet_preprocessed`
- DGX results root: `/nfs/home/jwang/nnunet/nnUNet_results`
- WBP hierarchy file format: `<nnUNet_raw>/<dataset_name>/hierarchy.json` with top-level `Label mapping`
- Trainer class: `nnUNetTrainerHierarchicalCrossEntropyLoss_5LevelHierarchy_NoMirroring`
- Method label: `L_hxe+seg`

## Scope Rules

- Implement HXE as a distinct Bertinetto-style hierarchy loss over leaf logits.
- HXE may be combined with hard dense CE in the trainer because the baseline label is explicitly `L_hxe+seg`.
- Do not implement soft-label CE for hierarchy distances in this plan.
- If soft-label CE is enabled by a subclass or config, fail loudly with `NotImplementedError`.
- Allow only WBP/nnU-Net compatibility adaptations: dense target handling, WBP hierarchy parsing, ignore-label support, deep-supervision wrapping, and dataset path plumbing.

## File Structure

- Create `training/loss/hierarchical_ce.py`: leaf path extraction, sibling groups, and `HierarchicalCrossEntropyLoss`.
- Modify `tests/test_tree_losses.py`: mathematical tests for HXE path extraction and dense segmentation behavior.
- Create `training/nnUNetTrainer/network_training/nnUNetTrainerHierarchicalCrossEntropyLoss.py`: HXE+CE trainer and no-mirroring variants.
- Modify `tests/test_wbp_priority1_baselines.py`: trainer construction tests for HXE+CE.
- Modify `scripts/generate_wbp_subject_metrics.py`: map the HXE trainer to `L_hxe+seg`.
- Modify `tests/test_wbp_priority1_reporting.py`: reporting label and opt-in order tests.
- Modify `scripts/dgx/run_wbp_priority1_baselines.sh`: write `L_hxe+seg` in the manifest.
- Modify `README.md`: document import verification commands for the HXE trainer.

### Task 1: Implement HXE Tree Utilities

**Files:**
- Create: `training/loss/hierarchical_ce.py`
- Modify: `tests/test_tree_losses.py`

- [ ] **Step 1: Write failing tree utility tests**

Add these tests to `tests/test_tree_losses.py`:

- `test_hxe_leaf_paths_extract_root_to_leaf_paths`: verifies root-to-leaf paths for a small tree.
- `test_hxe_sibling_groups_extract_reachable_child_groups`: verifies parent-to-children groups reachable from the root.

The tests must use a small acyclic tree where the expected paths and sibling groups are written explicitly.

- [ ] **Step 2: Verify utility tests fail before implementation**

Run:

```bash
pytest tests/test_tree_losses.py -k "hxe_leaf_paths or hxe_sibling_groups" -v
```

Expected: failure because `training/loss/hierarchical_ce.py` or the utility functions are missing.

- [ ] **Step 3: Implement utility functions**

Create `training/loss/hierarchical_ce.py` with:

```python
from collections import defaultdict

import torch
from torch import nn
```

Add these public functions:

```python
def leaf_paths(edge_list, root_node):
    """Return root-to-leaf node paths for the tree reachable from root_node."""

def sibling_groups(edge_list, root_node):
    """Return reachable sibling groups as parent_node -> child_nodes."""
```

Implementation requirements:

- Convert parent and child node ids to integers.
- Reject edges with fewer than parent and child entries.
- Reject nodes with multiple parents.
- Reject cycles reachable from `root_node`.
- Return leaf paths as `leaf_node -> tuple(path_nodes)`.
- Return sibling groups as `parent_node -> tuple(sorted(child_nodes))`.

- [ ] **Step 4: Verify utility tests pass**

Run:

```bash
pytest tests/test_tree_losses.py -k "hxe_leaf_paths or hxe_sibling_groups" -v
```

Expected: selected utility tests pass.

- [ ] **Step 5: Commit**

```bash
git add training/loss/hierarchical_ce.py tests/test_tree_losses.py
git commit -m "feat: add HXE hierarchy utilities"
```

### Task 2: Implement Hierarchical Cross Entropy Loss

**Files:**
- Modify: `training/loss/hierarchical_ce.py`
- Modify: `tests/test_tree_losses.py`

- [ ] **Step 1: Write failing HXE loss tests**

Add these tests to `tests/test_tree_losses.py`:

- `test_hxe_matches_manual_sibling_conditional_probabilities`: computes `-log(P(child | parent) + eps)` by hand.
- `test_hxe_adds_eps_inside_log_without_clamping_conditional_probability`: verifies epsilon placement.
- `test_hxe_treats_background_as_normal_leaf_by_default`: class `0` participates as an ordinary leaf.
- `test_hxe_uses_explicit_edge_weights_and_class_order`: explicit edge weights override depth weighting and `id_classes` controls channels.
- `test_hxe_differs_from_treeweighted_all_node_ce`: HXE is not equivalent to current all-node tree-weighted CE.
- `test_hxe_supports_dense_3d_targets_and_reductions`: supports dense 3D targets and `none`, `mean`, `sum`.
- `test_hxe_accumulates_half_precision_logits_in_float`: half-precision logits use float accumulation for probability sums.
- `test_hxe_ignore_label_excludes_voxels_from_mean`: ignored voxels do not contribute to mean reduction.

- [ ] **Step 2: Verify HXE loss tests fail before implementation**

Run:

```bash
pytest tests/test_tree_losses.py -k hxe -v
```

Expected: failures show missing or incomplete `HierarchicalCrossEntropyLoss`.

- [ ] **Step 3: Implement the loss class**

In `training/loss/hierarchical_ce.py`, add:

```python
class HierarchicalCrossEntropyLoss(nn.Module):
    def __init__(
        self,
        edge_list,
        root_node,
        id_classes=None,
        edge_weight_mode="depth",
        alpha=0.5,
        edge_weights=None,
        ignore_label=None,
        eps=1e-6,
        reduction="mean",
    ):
        super().__init__()
```

Implementation requirements:

- Validate `reduction` as `mean`, `sum`, or `none`.
- Require positive `eps`.
- Support `edge_weight_mode` values `depth` and `explicit`.
- Derive reachable leaf nodes from `leaf_paths`.
- Validate `id_classes` contains exactly the reachable leaf nodes, with no duplicates and no negative ids.
- Build descendant masks from each internal node to leaf channels.
- Convert target shapes `(B, *spatial)` and `(B, 1, *spatial)` to flattened class targets.
- Convert target class ids to channel indices using the registered mapping.
- Apply `softmax` over leaf logits.
- For each target path edge, compute conditional sibling probability from descendant leaf masses.
- Add `-log(cond_prob + eps)` weighted by either `alpha ** depth` or explicit edge weight.
- Exclude `ignore_label` voxels from the selected reduction.
- Return differentiable zero when all voxels are ignored.

- [ ] **Step 4: Verify HXE loss tests pass**

Run:

```bash
pytest tests/test_tree_losses.py -k hxe -v
```

Expected: all selected HXE tests pass.

- [ ] **Step 5: Commit**

```bash
git add training/loss/hierarchical_ce.py tests/test_tree_losses.py
git commit -m "feat: add hierarchical cross entropy loss"
```

### Task 3: Add HXE+CE nnU-Net Trainer

**Files:**
- Create: `training/nnUNetTrainer/network_training/nnUNetTrainerHierarchicalCrossEntropyLoss.py`
- Modify: `tests/test_wbp_priority1_baselines.py`
- Modify: `README.md`

- [ ] **Step 1: Write failing trainer tests**

Add or confirm these tests in `tests/test_wbp_priority1_baselines.py`:

- `test_hxe_trainer_imports_expected_classes`
- `test_hxe_and_ce_loss_combines_terms`
- `test_hxe_and_ce_loss_all_ignored_target_is_finite_zero`
- `test_hxe_trainer_uses_deep_supervised_base_loss_when_hierarchy_missing`
- `test_hxe_trainer_builds_hxe_ce_loss_from_hierarchy`
- `test_hxe_trainer_uses_base_loss_for_region_labels`
- `test_hxe_trainer_wires_ignore_label_into_hxe_and_ce`
- `test_hxe_trainer_soft_label_ce_gate_raises`

- [ ] **Step 2: Verify trainer tests fail before implementation**

Run:

```bash
pytest tests/test_wbp_priority1_baselines.py -k hxe -v
```

Expected: failures show the missing trainer module or missing HXE+CE behavior.

- [ ] **Step 3: Implement trainer module**

Create `training/nnUNetTrainer/network_training/nnUNetTrainerHierarchicalCrossEntropyLoss.py` with public classes:

- `HXE_and_CE_loss`
- `nnUNetTrainerHierarchicalCrossEntropyLoss`
- `nnUNetTrainerHierarchicalCrossEntropyLossNoMirroring`
- `nnUNetTrainerHierarchicalCrossEntropyLoss_5LevelHierarchy_NoMirroring`

Implementation requirements:

- Set `method_label = "L_hxe+seg"`.
- Set `hxe_alpha = 0.5`.
- Set `enable_soft_label_ce = False`.
- Raise `NotImplementedError` if `enable_soft_label_ce` is true.
- Load hierarchy from `<nnUNet_raw>/<dataset_name>/hierarchy.json`.
- Use `Reader`, `json_to_edge_list`, and `load_json` for hierarchy parsing.
- Use `HierarchicalCrossEntropyLoss` for HXE.
- Use hard dense `torch.nn.CrossEntropyLoss` for the CE term.
- Pass `ignore_index` to CE when `label_manager.ignore_label` is set.
- Return differentiable zero CE when all target voxels are ignored.
- Fall back to base segmentation loss when hierarchy is missing, region labels are active, or leaf ids do not match dense channel ids.
- Wrap the final HXE+CE loss for deep supervision using the existing wrapper pattern.

- [ ] **Step 4: Add README import checks**

Add these commands to the trainer import verification section:

```bash
python -c "from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerHierarchicalCrossEntropyLoss import nnUNetTrainerHierarchicalCrossEntropyLossNoMirroring; print('Success!')"
python -c "from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerHierarchicalCrossEntropyLoss import nnUNetTrainerHierarchicalCrossEntropyLoss_5LevelHierarchy_NoMirroring; print('Success!')"
```

- [ ] **Step 5: Verify trainer tests pass**

Run:

```bash
pytest tests/test_wbp_priority1_baselines.py -k hxe -v
```

Expected: all selected HXE trainer tests pass.

- [ ] **Step 6: Commit**

```bash
git add training/nnUNetTrainer/network_training/nnUNetTrainerHierarchicalCrossEntropyLoss.py tests/test_wbp_priority1_baselines.py README.md
git commit -m "feat: add HXE CE nnUNet trainer"
```

### Task 4: Add Reporting And DGX Labels

**Files:**
- Modify: `scripts/generate_wbp_subject_metrics.py`
- Modify: `tests/test_wbp_priority1_reporting.py`
- Modify: `scripts/dgx/run_wbp_priority1_baselines.sh`

- [ ] **Step 1: Write failing reporting tests**

In `tests/test_wbp_priority1_reporting.py`, require:

- `METHOD_LABELS["nnUNetTrainerHierarchicalCrossEntropyLoss_5LevelHierarchy_NoMirroring"] == "L_hxe+seg"`.
- The HXE trainer is not part of default `TRAINER_ORDER`.
- The HXE trainer appears in `PRIORITY1_TRAINER_ORDER`.
- Explicit trainer filters can select the HXE trainer.
- Unknown trainer filters still raise `ValueError` with valid Priority 1 options.

- [ ] **Step 2: Verify reporting test failure**

Run:

```bash
pytest tests/test_wbp_priority1_reporting.py -v
```

Expected: failure if the label or opt-in trainer order is missing.

- [ ] **Step 3: Update reporting label**

In `scripts/generate_wbp_subject_metrics.py`, include:

```python
METHOD_LABELS = {
    "nnUNetTrainerHierarchicalCrossEntropyLoss_5LevelHierarchy_NoMirroring": "L_hxe+seg",
}
```

Keep the full existing `METHOD_LABELS` dictionary and add or preserve the HXE entry.

- [ ] **Step 4: Update DGX manifest method label**

In `scripts/dgx/run_wbp_priority1_baselines.sh`, the HXE block must pass:

```bash
plan_or_run_baseline \
  "L_hxe+seg" \
  "nnUNetTrainerHierarchicalCrossEntropyLoss_5LevelHierarchy_NoMirroring"
```

- [ ] **Step 5: Verify reporting tests and shell syntax**

Run:

```bash
pytest tests/test_wbp_priority1_reporting.py -v
bash -n scripts/dgx/run_wbp_priority1_baselines.sh
```

Expected: reporting tests pass and shell syntax check exits with code `0`.

- [ ] **Step 6: Commit**

```bash
git add scripts/generate_wbp_subject_metrics.py tests/test_wbp_priority1_reporting.py scripts/dgx/run_wbp_priority1_baselines.sh
git commit -m "feat: label HXE baseline"
```

### Task 5: Verify HXE End To End Locally

**Files:**
- Verify: `tests/test_tree_losses.py`
- Verify: `tests/test_wbp_priority1_baselines.py`
- Verify: `tests/test_wbp_priority1_reporting.py`
- Verify: `scripts/dgx/run_wbp_priority1_baselines.sh`

- [ ] **Step 1: Run focused local verification**

Run:

```bash
pytest tests/test_tree_losses.py tests/test_wbp_priority1_baselines.py tests/test_wbp_priority1_reporting.py -v
bash -n scripts/dgx/run_wbp_priority1_baselines.sh
```

Expected: all tests pass and shell syntax check exits with code `0`.

- [ ] **Step 2: Scan HXE labels and soft-label gate**

Run:

```bash
rg -n "L_hxe\\+seg|enable_soft_label_ce|Soft-label CE|HierarchicalCrossEntropyLoss" README.md docs scripts tests training
```

Expected: matches show `L_hxe+seg` labels, explicit soft-label CE deferral, and HXE loss/trainer references.

### Task 6: Run HXE On DGX

**Files:**
- Execute: `scripts/dgx/run_wbp_priority1_baselines.sh`
- Produce: `outputs/priority1/wbp_priority1_representative_manifest.csv`
- Produce predictions under: `<nnUNet_raw>/<test_dataset>/labelsTs_predicted_<train_id>/nnUNetTrainerHierarchicalCrossEntropyLoss_5LevelHierarchy_NoMirroring/`

- [ ] **Step 1: Verify imports through the installed nnU-Net overlay**

Run on DGX:

```bash
INSTALL_EXTENSIONS=1 MODE=plan METHODS=hxe bash scripts/dgx/run_wbp_priority1_baselines.sh
```

Expected: `HXE import OK` and a manifest row with method `L_hxe+seg`.

- [ ] **Step 2: Run representative training and prediction**

Run on DGX:

```bash
MODE=run METHODS=hxe TRAIN_ID=3062 TRAIN_DATASET=Dataset3062_mindaomic_remap TEST_DATASET=Dataset2154_mind_remap FOLD=0 CONFIG=3d_fullres bash scripts/dgx/run_wbp_priority1_baselines.sh
```

Expected:

- Training command uses `nnUNetTrainerHierarchicalCrossEntropyLoss_5LevelHierarchy_NoMirroring`.
- Prediction command writes into the matching trainer prediction folder.
- Manifest row reports `L_hxe+seg`.

## Definition Of Done

- [ ] `HierarchicalCrossEntropyLoss` is implemented as a distinct tested loss.
- [ ] HXE path extraction and sibling-group utilities reject invalid trees.
- [ ] HXE supports dense 3D targets, explicit class order, explicit edge weights, reductions, half-precision logits, and ignore labels.
- [ ] HXE trainer combines HXE with hard dense CE under label `L_hxe+seg`.
- [ ] Soft-label CE remains explicitly deferred and raises `NotImplementedError` if enabled.
- [ ] HXE reporting label is `L_hxe+seg`.
- [ ] DGX manifest label is `L_hxe+seg`.
- [ ] Local tests and shell syntax checks pass.
- [ ] Representative HXE predictions exist or the DGX run status is recorded.

## Self-Review

- Spec coverage: this plan covers the HXE loss, trainer wiring, soft-label gate, reporting label, DGX manifest, local verification, and DGX execution.
- Placeholder scan: no placeholder markers or incomplete steps remain.
- Type consistency: trainer class names, method label `L_hxe+seg`, file paths, and test names match the repo surface.
