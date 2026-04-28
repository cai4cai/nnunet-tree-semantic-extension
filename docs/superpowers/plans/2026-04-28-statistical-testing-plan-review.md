# Statistical Testing Plan Review Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Revise the Priority 2 statistical-testing plan so it actually answers the reviewer request for paired per-subject tests, uncertainty, multiple-comparison correction, and seed-repeat evidence.

**Architecture:** Keep subject-metric generation, statistical testing, seed-repeat aggregation, and manuscript formatting as separate stages. Use the retained single-seed predictions for immediate paired Wilcoxon evidence, but add an explicit seed-matched repeat-run path because the reviewer requested 3 to 5 seeds and the current plan cannot satisfy that with `seed=single` metadata.

**Tech Stack:** Python, CSV, NumPy, SciPy, pytest, nnU-Net v2 result layout, LaTeX table output, DGX/Run:AI for repeated training/inference.

---

## Review Verdict

The current Notion plan is a good start for recovering subject-level metrics and running matched Wilcoxon tests, but it does not satisfy the reviewer comment as written.

Blocking issues:

- The plan explicitly says no multiple-comparison correction will be applied. The reviewer explicitly requires multiple-comparison correction.
- The plan keeps repeated-seed analysis out of Priority 2. The reviewer explicitly requires repeated runs with at least 3 to 5 seeds.
- The plan reports raw p-values in the proposed manuscript text. That should change to raw and adjusted p-values, with claims based on adjusted p-values.
- The plan uses `seed=single` for retained outputs. This is acceptable only as a limitation for the current retained predictions, not as a response to the repeated-run requirement.
- The acceptance criterion in Phase 3 says "no multiple-comparison correction is applied"; this must be replaced.

Recommended scope split:

- Priority 2A: finish immediate subject-level paired Wilcoxon testing on retained single-seed outputs, with multiple-comparison correction and conservative manuscript wording.
- Priority 2B: run seed-matched repeats for the final headline comparisons, regenerate metrics with real seed labels, and report seed variability plus corrected paired tests.

## File Structure

- Modify `scripts/generate_wbp_subject_metrics.py`: add optional seed metadata support so repeated predictions can be represented without hard-coded `seed=single`.
- Create `scripts/generate_wbp_wilcoxon_tests.py`: read subject-level metrics, validate matched subjects and seeds, run Wilcoxon tests, apply multiple-comparison correction, write CSV and LaTeX.
- Create `scripts/generate_wbp_seed_summary.py`: summarize per-seed aggregate performance as mean, standard deviation, median, and interquartile range.
- Create `tests/test_wbp_wilcoxon.py`: unit tests for pairing, Wilcoxon output, p-value correction, and LaTeX-safe formatting.
- Create `tests/test_wbp_seed_summary.py`: unit tests for seed-level aggregation and missing-seed validation.
- Modify `/home/jwang/Frontiers-in-AI/table/wbp_wilcoxon_tests.tex`: generated statistical table with raw and adjusted p-values.
- Modify manuscript text in `/home/jwang/Frontiers-in-AI`: update methods/results wording after outputs exist.

### Task 1: Replace The Plan's Statistical Scope

**Files:**
- Modify: Notion page "Priority 2 implementation plan - statistical testing"
- Reference: `docs/superpowers/plans/2026-04-28-statistical-testing-plan-review.md`

- [ ] **Step 1: Replace the Reporting Rules section**

Use this exact replacement text in the Notion plan:

```markdown
# Reporting Rules
- Use subject-level regenerated metrics for paired inference.
- Do not run paired tests from aggregate `score_<train_id>.txt` files alone.
- Run two-sided paired Wilcoxon signed-rank tests on matched subjects for each predefined train/test/method/metric comparison.
- Report raw p-values and multiple-comparison-adjusted p-values.
- Use Holm-Bonferroni correction as the primary family-wise error correction across all predefined WBP headline tests.
- Claims of statistical support must be based on adjusted p-values, not raw p-values.
- Use `seed=single` only for retained legacy predictions when no seed metadata exists.
- Add a separate repeated-seed analysis for seed-matched reruns. If repeated seeds cannot be generated before resubmission, state this explicitly as a limitation and avoid claiming the repeated-run requirement has been satisfied.
```

- [ ] **Step 2: Replace the Phase 3 acceptance criterion**

Use this exact replacement text:

```markdown
**Acceptance:** Each output row reports a paired Wilcoxon test on identical subjects, raw p-value, Holm-adjusted p-value, correction family size, median paired difference, and whether the comparison remains significant after correction.
```

- [ ] **Step 3: Replace the Phase 5 suggested methods text**

Use this exact replacement text:

```markdown
For WBP headline comparisons, subject-level Dice and NSD values were regenerated from retained predictions and labels for identical test cases. Statistical comparisons used two-sided paired Wilcoxon signed-rank tests on matched subjects. Raw and Holm-Bonferroni-adjusted p-values are reported, and significance claims are based on adjusted p-values. Repeated-seed experiments were run with seed-matched training and inference where available; otherwise, retained single-seed results are described as exploratory statistical evidence only.
```

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/plans/2026-04-28-statistical-testing-plan-review.md
git commit -m "docs: review WBP statistical testing plan"
```

### Task 2: Add Corrected Wilcoxon Test Implementation

**Files:**
- Create: `scripts/generate_wbp_wilcoxon_tests.py`
- Test: `tests/test_wbp_wilcoxon.py`

- [ ] **Step 1: Write failing correction and pairing tests**

Create `tests/test_wbp_wilcoxon.py` with tests for these exact behaviors:

```python
import csv
from pathlib import Path

import pytest

from scripts.generate_wbp_wilcoxon_tests import (
    holm_adjust,
    load_subject_metrics,
    paired_values,
    significance_marker,
)


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fields = ["train_dataset", "test_dataset", "subject_id", "seed", "method", "metric", "value"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_paired_values_requires_identical_subjects(tmp_path):
    csv_path = tmp_path / "metrics.csv"
    write_csv(
        csv_path,
        [
            {"train_dataset": "MB59", "test_dataset": "IXI", "subject_id": "s1", "seed": "single", "method": "L_seg", "metric": "Dice", "value": "0.80"},
            {"train_dataset": "MB59", "test_dataset": "IXI", "subject_id": "s2", "seed": "single", "method": "L_wass+seg", "metric": "Dice", "value": "0.84"},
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
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```bash
pytest tests/test_wbp_wilcoxon.py -v
```

Expected: FAIL because `scripts/generate_wbp_wilcoxon_tests.py` does not exist yet.

- [ ] **Step 3: Implement the script API**

Create `scripts/generate_wbp_wilcoxon_tests.py` with these public functions and signatures:

```python
def load_subject_metrics(path: Path) -> list[dict[str, str]]:
    """Return CSV rows from the subject-level metrics file."""

def paired_values(
    rows: list[dict[str, str]],
    train_dataset: str,
    test_dataset: str,
    seed: str,
    metric: str,
    proposed_method: str,
    comparator_method: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return proposed values, comparator values, and subject IDs in matched order."""

def holm_adjust(p_values: list[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values in the original input order."""

def significance_marker(adjusted_p_value: float) -> str:
    """Return ***, **, *, or an empty string based on adjusted p-value thresholds."""
```

Implementation requirements:

- `paired_values` must filter by `train_dataset`, `test_dataset`, `seed`, `metric`, and method.
- `paired_values` must raise a `ValueError` whose message starts with `subject mismatch` unless compared methods have identical subject IDs.
- Differences must be computed as `proposed_method - comparator_method`.
- Wilcoxon must use `scipy.stats.wilcoxon(differences, alternative="two-sided")`.
- Holm adjustment must be applied across all generated primary comparison rows.
- CSV output fields must be:

```python
[
    "comparison",
    "train_dataset",
    "test_dataset",
    "seed",
    "metric",
    "n_subjects",
    "median_difference",
    "p_value_raw",
    "p_value_holm",
    "correction_family_size",
    "significance_marker",
]
```

- [ ] **Step 4: Run unit tests**

Run:

```bash
pytest tests/test_wbp_wilcoxon.py -v
```

Expected: PASS.

- [ ] **Step 5: Run script on current subject metrics**

Run:

```bash
python scripts/generate_wbp_wilcoxon_tests.py \
  --subject-metrics outputs/wbp_subject_metrics.csv \
  --output-csv outputs/wbp_wilcoxon_tests.csv \
  --output-tex /home/jwang/Frontiers-in-AI/table/wbp_wilcoxon_tests.tex
```

Expected: script writes CSV and LaTeX outputs with raw and Holm-adjusted p-values.

- [ ] **Step 6: Commit**

```bash
git add scripts/generate_wbp_wilcoxon_tests.py tests/test_wbp_wilcoxon.py
git commit -m "feat: add corrected WBP Wilcoxon tests"
```

### Task 3: Add Real Seed Metadata Support

**Files:**
- Modify: `scripts/generate_wbp_subject_metrics.py`
- Test: `tests/test_wbp_seed_summary.py`

- [ ] **Step 1: Add a failing test for seed labels**

Create `tests/test_wbp_seed_summary.py` with this test:

```python
import csv
from pathlib import Path

from scripts.generate_wbp_seed_summary import load_seed_metrics, summarize_by_seed


def write_metrics(path: Path) -> None:
    fields = ["train_dataset", "test_dataset", "subject_id", "seed", "method", "metric", "value"]
    rows = [
        {"train_dataset": "MB59", "test_dataset": "IXI", "subject_id": "s1", "seed": "0", "method": "L_seg", "metric": "Dice", "value": "0.80"},
        {"train_dataset": "MB59", "test_dataset": "IXI", "subject_id": "s2", "seed": "0", "method": "L_seg", "metric": "Dice", "value": "0.82"},
        {"train_dataset": "MB59", "test_dataset": "IXI", "subject_id": "s1", "seed": "1", "method": "L_seg", "metric": "Dice", "value": "0.81"},
        {"train_dataset": "MB59", "test_dataset": "IXI", "subject_id": "s2", "seed": "1", "method": "L_seg", "metric": "Dice", "value": "0.83"},
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_seed_summary_reports_mean_and_sd(tmp_path):
    csv_path = tmp_path / "metrics.csv"
    write_metrics(csv_path)
    rows = load_seed_metrics(csv_path)
    summary = summarize_by_seed(rows)
    assert len(summary) == 1
    assert summary[0]["n_seeds"] == "2"
    assert float(summary[0]["mean_across_seeds"]) == 0.815
    assert float(summary[0]["sd_across_seeds"]) > 0.0
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```bash
pytest tests/test_wbp_seed_summary.py -v
```

Expected: FAIL because `scripts/generate_wbp_seed_summary.py` does not exist yet.

- [ ] **Step 3: Modify subject metric generation seed handling**

Modify `scripts/generate_wbp_subject_metrics.py`:

- Add `--seed-label`, default `single`.
- Add `--prediction-folder-template`, default `labelsTs_predicted_{train_id}`.
- Build prediction folder as:

```python
prediction_root = dataset_dir / args.prediction_folder_template.format(train_id=train_id, seed=args.seed_label)
```

- Replace hard-coded `"seed": "single"` in subject and class rows with the parsed `seed_label`.

- [ ] **Step 4: Implement seed summary script**

Create `scripts/generate_wbp_seed_summary.py` with:

- `load_seed_metrics(path: Path) -> list[dict[str, str]]`
- `summarize_by_seed(rows: list[dict[str, str]]) -> list[dict[str, str]]`
- CLI arguments `--subject-metrics` and `--output-csv`
- Output fields:

```python
[
    "train_dataset",
    "test_dataset",
    "method",
    "metric",
    "n_seeds",
    "mean_across_seeds",
    "sd_across_seeds",
    "median_across_seeds",
    "iqr_across_seeds",
]
```

- [ ] **Step 5: Run tests**

Run:

```bash
pytest tests/test_wbp_seed_summary.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add scripts/generate_wbp_subject_metrics.py scripts/generate_wbp_seed_summary.py tests/test_wbp_seed_summary.py
git commit -m "feat: support WBP repeated-seed metrics"
```

### Task 4: Generate Seed-Matched Repeated Runs

**Files:**
- Modify: `scripts/dgx/run_wbp_subject_metrics.sh`
- Create: `scripts/dgx/run_wbp_seed_repeats.sh`

- [ ] **Step 1: Choose seeds and freeze comparison set**

Use these seed labels unless compute budget requires reducing to 3:

```text
0, 1, 2, 3, 4
```

Minimum acceptable reviewer response:

```text
0, 1, 2
```

Primary repeated-seed comparisons:

```text
L_wass+seg vs L_seg
L_twce+seg vs L_seg
```

Primary metrics:

```text
Dice
NSD
Dice_small
NSD_small
```

- [ ] **Step 2: Create seed repeat runner**

Create `scripts/dgx/run_wbp_seed_repeats.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

SEEDS="${SEEDS:-0 1 2}"
NNUNET_ROOT="${NNUNET_ROOT:-/nfs/home/jwang/nnunet}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/wbp_seed_metrics}"

for seed in ${SEEDS}; do
  python scripts/generate_wbp_subject_metrics.py \
    --nnunet-root "${NNUNET_ROOT}" \
    --output-dir "${OUTPUT_ROOT}/seed_${seed}" \
    --metrics dice,nsd \
    --seed-label "${seed}" \
    --prediction-folder-template "labelsTs_predicted_{train_id}_seed_{seed}"
done
```

- [ ] **Step 3: Run repeated-seed metric generation**

Run:

```bash
bash scripts/dgx/run_wbp_seed_repeats.sh
```

Expected: one subject metrics CSV per seed under `outputs/wbp_seed_metrics/seed_<seed>/`.

- [ ] **Step 4: Merge repeated-seed subject metrics**

Run:

```bash
python - <<'PY'
import csv
from pathlib import Path

paths = sorted(Path("outputs/wbp_seed_metrics").glob("seed_*/wbp_subject_metrics.csv"))
out = Path("outputs/wbp_subject_metrics_repeated_seeds.csv")
fields = ["train_dataset", "test_dataset", "subject_id", "seed", "method", "metric", "value"]
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for path in paths:
        with path.open(newline="", encoding="utf-8") as src:
            for row in csv.DictReader(src):
                writer.writerow(row)
print(out)
PY
```

Expected: `outputs/wbp_subject_metrics_repeated_seeds.csv` contains all seeds with real seed labels.

- [ ] **Step 5: Generate corrected repeated-seed Wilcoxon outputs**

Run:

```bash
python scripts/generate_wbp_wilcoxon_tests.py \
  --subject-metrics outputs/wbp_subject_metrics_repeated_seeds.csv \
  --output-csv outputs/wbp_wilcoxon_tests_repeated_seeds.csv \
  --output-tex /home/jwang/Frontiers-in-AI/table/wbp_wilcoxon_tests_repeated_seeds.tex
```

Expected: corrected statistical tables are generated from seed-labeled subject rows.

- [ ] **Step 6: Generate seed summary**

Run:

```bash
python scripts/generate_wbp_seed_summary.py \
  --subject-metrics outputs/wbp_subject_metrics_repeated_seeds.csv \
  --output-csv outputs/wbp_seed_summary.csv
```

Expected: seed summary reports `n_seeds`, mean, standard deviation, median, and IQR for each train/test/method/metric cell.

- [ ] **Step 7: Commit**

```bash
git add scripts/dgx/run_wbp_seed_repeats.sh scripts/dgx/run_wbp_subject_metrics.sh
git commit -m "chore: add WBP repeated-seed metric runner"
```

### Task 5: Manuscript Update

**Files:**
- Modify: `/home/jwang/Frontiers-in-AI/table/wbp_wilcoxon_tests.tex`
- Modify: `/home/jwang/Frontiers-in-AI/table/wbp_wilcoxon_tests_repeated_seeds.tex`
- Modify: manuscript `.tex` files under `/home/jwang/Frontiers-in-AI`

- [ ] **Step 1: Add statistical methods wording**

Use this text:

```latex
For WBP headline comparisons, subject-level Dice and NSD values were regenerated from retained prediction and label volumes for identical test cases. Pairwise comparisons used two-sided Wilcoxon signed-rank tests on matched subjects. We report median paired differences, raw p-values, and Holm-Bonferroni-adjusted p-values across the predefined WBP headline comparison family. Statistical support is claimed only when the adjusted p-value is below 0.05.
```

- [ ] **Step 2: Add repeated-seed wording only if seed repeats are complete**

Use this text only after 3 to 5 seed-matched runs exist for all compared methods:

```latex
To assess run-to-run variability, each headline configuration was repeated with seed-matched training and inference using seeds 0, 1, and 2. We report mean and standard deviation across seeds in addition to the matched-subject Wilcoxon tests.
```

- [ ] **Step 3: Add limitation wording if seed repeats are not complete**

Use this text if repeated seeds are not finished before resubmission:

```latex
Repeated-seed experiments were not available for all WBP configurations in the retained result archive, so single-seed statistical tests are reported as paired subject-level evidence rather than run-to-run variability estimates.
```

- [ ] **Step 4: Verify manuscript claims**

Run:

```bash
rg -n "significant|statistical|p-value|Wilcoxon|seed" /home/jwang/Frontiers-in-AI
```

Expected: every claim of statistical support is tied to adjusted p-values or explicitly framed as exploratory if only single-seed outputs are available.

## Definition Of Done

- [ ] The Notion plan no longer says multiple-comparison correction is out of scope.
- [ ] The Wilcoxon script reports raw and Holm-adjusted p-values.
- [ ] The manuscript bases significance claims on adjusted p-values.
- [ ] The repeated-seed requirement is either completed with 3 to 5 seed-matched runs or explicitly disclosed as not satisfied.
- [ ] Tests cover subject pairing, seed pairing, p-value adjustment, marker formatting, and seed summaries.
