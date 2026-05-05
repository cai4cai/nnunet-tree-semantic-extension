# WBP Pure GWDL Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the Fidon-style Generalized Wasserstein Dice Loss baseline as the pure reviewer-facing `L_gwdl` method, without an auxiliary CE term.

**Architecture:** Keep the existing lightweight nnU-Net extension pattern: add the loss to `training/loss/treewasserstein.py`, wire it through `training/nnUNetTrainer/network_training/nnUNetTrainerGeneralizedWassersteinDiceLoss.py`, and keep reporting opt-in until predictions exist. The trainer class names remain stable for nnU-Net command compatibility, but method labels and manifests must report pure `L_gwdl`, not a CE-combined GWDL label.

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
- Trainer class: `nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring`
- Method label: `L_gwdl`

## Scope Rules

- Implement GWDL as a distinct loss, not as a modification of the existing `WassersteinBasedLoss`.
- Do not combine GWDL with CE or Dice in the Priority 1 baseline objective.
- Preserve existing `L_seg`, `L_twce+seg`, and `L_wass+seg` behavior.
- Allow only WBP/nnU-Net compatibility adaptations: dense target handling, class-order mapping, hierarchy JSON parsing, deep-supervision wrapping, and dataset path plumbing.
- Use fallback base segmentation loss only when GWDL cannot be used safely, such as missing hierarchy metadata, region targets, or ignore-label targets.

## File Structure

- Modify `tests/test_tree_losses.py`: mathematical tests for `GeneralizedWassersteinDiceLoss`.
- Modify `training/loss/treewasserstein.py`: add `GeneralizedWassersteinDiceLoss` while preserving `WassersteinBasedLoss`.
- Modify `tests/test_wbp_priority1_baselines.py`: trainer construction tests for pure GWDL.
- Modify `training/nnUNetTrainer/network_training/nnUNetTrainerGeneralizedWassersteinDiceLoss.py`: pure GWDL trainer and no-mirroring variants.
- Modify `scripts/generate_wbp_subject_metrics.py`: map the GWDL trainer to `L_gwdl`.
- Modify `tests/test_wbp_priority1_reporting.py`: reporting label and opt-in order tests.
- Modify `scripts/dgx/run_wbp_priority1_baselines.sh`: write `L_gwdl` in the manifest.
- Modify `README.md`: document import verification commands for the GWDL trainer.

### Task 1: Protect Existing Wasserstein Behavior

**Files:**
- Modify: `tests/test_tree_losses.py`
- Verify: `training/loss/treewasserstein.py`

- [ ] **Step 1: Write current-behavior regression tests**

Add or confirm these tests in `tests/test_tree_losses.py`:

- `test_wasserstein_ground_distance_matrix_is_symmetric`
- `test_wasserstein_forward_respects_alpha_beta`
- `test_wasserstein_distance_ignores_background_target`
- `test_wasserstein_example_calling_case`

The tests must use small hierarchies and tensor values where the expected Wasserstein behavior can be checked directly.

- [ ] **Step 2: Run current Wasserstein tests**

Run:

```bash
pytest tests/test_tree_losses.py -k wasserstein -v
```

Expected: the existing `WassersteinBasedLoss` tests pass before any GWDL implementation change.

- [ ] **Step 3: Commit**

```bash
git add tests/test_tree_losses.py
git commit -m "test: lock current Wasserstein loss behavior"
```

### Task 2: Add Generalized Wasserstein Dice Loss

**Files:**
- Modify: `training/loss/treewasserstein.py`
- Modify: `tests/test_tree_losses.py`

- [ ] **Step 1: Write failing GWDL tests**

Add these tests to `tests/test_tree_losses.py`:

- `test_generalized_wasserstein_dice_perfect_prediction_near_zero`: perfect foreground/background logits produce near-zero loss.
- `test_generalized_wasserstein_dice_penalizes_siblings_less_than_distant_classes`: a sibling error has lower loss than a distant-branch error.
- `test_generalized_wasserstein_dice_handles_background_with_zero_alpha`: background uses alpha zero by default.
- `test_generalized_wasserstein_dice_matches_soft_prediction_formula`: soft probabilities match a hand-computed numerator and denominator.
- `test_generalized_wasserstein_dice_rejects_invalid_distance_matrix`: non-square, negative, non-finite, and nonzero-diagonal matrices raise `ValueError`.
- `test_generalized_wasserstein_dice_supports_dense_3d_targets_and_reductions`: `(B, D, H, W)` and `(B, 1, D, H, W)` targets work with `none`, `mean`, and `sum`.
- `test_generalized_wasserstein_dice_uses_explicit_hierarchy_class_order`: `id_classes` controls channel-to-class mapping.

- [ ] **Step 2: Verify tests fail for the missing class**

Run:

```bash
pytest tests/test_tree_losses.py -k generalized_wasserstein -v
```

Expected: failure because `GeneralizedWassersteinDiceLoss` is not implemented.

- [ ] **Step 3: Implement the loss class**

In `training/loss/treewasserstein.py`, add:

```python
class GeneralizedWassersteinDiceLoss(_Loss):
    def __init__(
        self,
        dist_matrix=None,
        edges=None,
        root_node=None,
        id_classes=None,
        background_class=0,
        alpha=None,
        smooth_nr=1e-5,
        smooth_dr=1e-5,
        reduction="mean",
        device=None,
    ):
        super().__init__()
```

The implementation must:

- Accept exactly one source for the distance matrix: `dist_matrix` or `edges`.
- Require `root_node` when `edges` is provided.
- Validate `reduction` is one of `mean`, `sum`, or `none`.
- Derive leaf class order from sorted hierarchy leaves when `id_classes` is omitted.
- Validate a finite, non-negative, square distance matrix with a zero diagonal.
- Normalize distances by the maximum finite distance.
- Register `M`, `alpha`, and class-index mapping as buffers.
- Default class `0` alpha to `0.0` and foreground alpha to `1.0`.
- Convert targets from `(B, *spatial)` or `(B, 1, *spatial)` to flattened class indices.
- Raise `ValueError` when target ids are outside `id_classes`.
- Compute the GWDL objective from voxel-wise Wasserstein disagreement and generalized true positives.

- [ ] **Step 4: Verify GWDL tests pass**

Run:

```bash
pytest tests/test_tree_losses.py -k generalized_wasserstein -v
```

Expected: all selected GWDL tests pass.

- [ ] **Step 5: Commit**

```bash
git add training/loss/treewasserstein.py tests/test_tree_losses.py
git commit -m "feat: add generalized Wasserstein Dice loss"
```

### Task 3: Add Pure GWDL nnU-Net Trainer

**Files:**
- Modify: `training/nnUNetTrainer/network_training/nnUNetTrainerGeneralizedWassersteinDiceLoss.py`
- Modify: `tests/test_wbp_priority1_baselines.py`
- Modify: `README.md`

- [ ] **Step 1: Write failing trainer tests**

Add or confirm these tests in `tests/test_wbp_priority1_baselines.py`:

- `test_gwdl_trainer_imports_expected_classes`: trainer classes are importable and no CE-combined GWDL wrapper is exposed.
- `test_gwdl_trainer_exposes_pure_gwdl_loss`: the trainer test surface represents pure GWDL, not CE-combined GWDL.
- `test_gwdl_trainer_uses_deep_supervised_base_loss_when_hierarchy_missing`: missing hierarchy falls back to base segmentation loss wrapped for deep supervision.
- `test_gwdl_trainer_builds_pure_gwdl_loss_from_hierarchy`: valid hierarchy returns `GeneralizedWassersteinDiceLoss` directly.
- `test_gwdl_no_mirroring_nested_sibling_leaf_distances_are_nonzero`: five-level no-mirroring variants construct nonzero sibling distances.

- [ ] **Step 2: Verify trainer tests fail before implementation**

Run:

```bash
pytest tests/test_wbp_priority1_baselines.py -k gwdl -v
```

Expected: failures show the missing trainer module or a CE-combined wrapper being returned.

- [ ] **Step 3: Implement pure trainer wiring**

In `training/nnUNetTrainer/network_training/nnUNetTrainerGeneralizedWassersteinDiceLoss.py`:

- Use module docstring text `Generalized Wasserstein Dice nnU-Net trainer`.
- Do not import `torch` solely for CE composition.
- Do not define a CE-combined GWDL wrapper.
- Implement `nnUNetTrainerGeneralizedWassersteinDiceLoss._build_loss()` to load hierarchy JSON, create `GeneralizedWassersteinDiceLoss`, and return it through `_wrap_loss_for_deep_supervision()`.
- Print warnings using pure `GWDL`, not CE-combined GWDL wording.
- Keep fallback behavior for missing hierarchy, region labels, and ignore labels.
- Keep no-mirroring variants:
	- `nnUNetTrainerGeneralizedWassersteinDiceLossNoMirroring`
	- `nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring`
- Keep five-level hierarchy weights `[1, 0.1, 0.01, 0.001, 0.0001]`.

- [ ] **Step 4: Add README import checks**

Add these commands to the trainer import verification section:

```bash
python -c "from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerGeneralizedWassersteinDiceLoss import nnUNetTrainerGeneralizedWassersteinDiceLossNoMirroring; print('Success!')"
python -c "from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerGeneralizedWassersteinDiceLoss import nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring; print('Success!')"
```

- [ ] **Step 5: Verify trainer tests pass**

Run:

```bash
pytest tests/test_wbp_priority1_baselines.py -k gwdl -v
```

Expected: all selected GWDL trainer tests pass.

- [ ] **Step 6: Commit**

```bash
git add training/nnUNetTrainer/network_training/nnUNetTrainerGeneralizedWassersteinDiceLoss.py tests/test_wbp_priority1_baselines.py README.md
git commit -m "feat: add pure GWDL nnUNet trainer"
```

### Task 4: Add Reporting And DGX Labels

**Files:**
- Modify: `scripts/generate_wbp_subject_metrics.py`
- Modify: `tests/test_wbp_priority1_reporting.py`
- Modify: `scripts/dgx/run_wbp_priority1_baselines.sh`

- [ ] **Step 1: Write failing reporting tests**

In `tests/test_wbp_priority1_reporting.py`, require:

- `METHOD_LABELS["nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring"] == "L_gwdl"`.
- The GWDL trainer is not part of default `TRAINER_ORDER`.
- The GWDL trainer appears in `PRIORITY1_TRAINER_ORDER`.
- Explicit trainer filters can select the GWDL trainer.
- Unknown trainer filters still raise `ValueError` with valid Priority 1 options.

- [ ] **Step 2: Verify reporting test failure**

Run:

```bash
pytest tests/test_wbp_priority1_reporting.py -v
```

Expected: failure if the label still uses CE-combined GWDL wording or the trainer is not opt-in.

- [ ] **Step 3: Update reporting label**

In `scripts/generate_wbp_subject_metrics.py`, set:

```python
METHOD_LABELS = {
    "nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring": "L_gwdl",
}
```

Keep the full existing `METHOD_LABELS` dictionary and only change the GWDL entry.

- [ ] **Step 4: Update DGX manifest method label**

In `scripts/dgx/run_wbp_priority1_baselines.sh`, the GWDL block must pass:

```bash
plan_or_run_baseline \
  "L_gwdl" \
  "nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring"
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
git commit -m "feat: label pure GWDL baseline"
```

### Task 5: Verify GWDL End To End Locally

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

- [ ] **Step 2: Scan stale labels**

Run:

```bash
python - <<'PY'
import pathlib

stale = [
    "L_gwdl" + "+ce",
    "GWDL" + "+CE",
    "gwdl" + "+ce",
    "Generalized Wasserstein Dice" + " plus cross-entropy",
    "GWDL" + " CE",
]
roots = ["README.md", "docs", "scripts", "tests", "training"]
matches = []
for root in roots:
    path = pathlib.Path(root)
    paths = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    for candidate in paths:
        text = candidate.read_text(errors="ignore")
        for line_number, line in enumerate(text.splitlines(), 1):
            if any(pattern in line for pattern in stale):
                matches.append(f"{candidate}:{line_number}:{line}")

if matches:
    print("\n".join(matches))
    raise SystemExit(1)
PY
```

Expected: no matches.

- [ ] **Step 3: Commit verification-only documentation updates**

If this task changes only documentation or comments, commit them with:

```bash
git add docs README.md
git commit -m "docs: align GWDL baseline wording"
```

Skip this commit when there are no documentation changes.

### Task 6: Run GWDL On DGX

**Files:**
- Execute: `scripts/dgx/run_wbp_priority1_baselines.sh`
- Produce: `outputs/priority1/wbp_priority1_representative_manifest.csv`
- Produce predictions under: `<nnUNet_raw>/<test_dataset>/labelsTs_predicted_<train_id>/nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring/`

- [ ] **Step 1: Verify imports through the installed nnU-Net overlay**

Run on DGX:

```bash
INSTALL_EXTENSIONS=1 MODE=plan METHODS=gwdl bash scripts/dgx/run_wbp_priority1_baselines.sh
```

Expected: `GWDL import OK` and a manifest row with method `L_gwdl`.

- [ ] **Step 2: Run representative training and prediction**

Run on DGX:

```bash
MODE=run METHODS=gwdl TRAIN_ID=3062 TRAIN_DATASET=Dataset3062_mindaomic_remap TEST_DATASET=Dataset2154_mind_remap FOLD=0 CONFIG=3d_fullres bash scripts/dgx/run_wbp_priority1_baselines.sh
```

Expected:

- Training command uses `nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring`.
- Prediction command writes into the matching trainer prediction folder.
- Manifest row reports `L_gwdl`.

## Definition Of Done

- [ ] `GeneralizedWassersteinDiceLoss` is implemented as a distinct tested loss.
- [ ] `WassersteinBasedLoss` behavior remains unchanged.
- [ ] GWDL trainer returns pure `GeneralizedWassersteinDiceLoss` for valid hierarchy datasets.
- [ ] No CE-combined GWDL wrapper or auxiliary CE term remains.
- [ ] GWDL reporting label is `L_gwdl`.
- [ ] DGX manifest label is `L_gwdl`.
- [ ] Local tests and shell syntax checks pass.
- [ ] Representative GWDL predictions exist or the DGX run status is recorded.

## Self-Review

- Spec coverage: this plan covers the GWDL loss, pure trainer wiring, reporting label, DGX manifest, local verification, and DGX execution.
- Placeholder scan: no placeholder markers or incomplete steps remain.
- Type consistency: trainer class names, method label `L_gwdl`, file paths, and test names match the repo surface.
