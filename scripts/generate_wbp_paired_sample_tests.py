#!/usr/bin/env python3
"""Generate paired-sample WBP statistical tests from subject-level metrics."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy import stats


TRAIN_DATASETS = ["MB59", "AOMIC", "IXI"]
TEST_DATASETS = ["IXI", "MB42", "AOMIC"]
PRIMARY_METRICS = ["Dice", "NSD", "Dice_small", "NSD_small"]
PRIMARY_COMPARISONS = [
    ("L_wass+seg", "L_seg"),
    ("L_twce+seg", "L_seg"),
]

METHOD_LATEX = {
    "L_seg": r"$\loss_{seg}$",
    "L_twce+seg": r"$\loss_{twce+seg}$",
    "L_wass+seg": r"$\loss_{wass+seg}$",
}

CSV_FIELDS = [
    "comparison",
    "train_dataset",
    "test_dataset",
    "metric",
    "n_subjects",
    "mean_difference",
    "median_difference",
    "test_statistic",
    "p_value_raw",
    "p_value_holm",
    "correction_family_size",
    "significance_marker",
]


@dataclass(frozen=True)
class SubjectMetricRow:
    train_dataset: str
    test_dataset: str
    subject_id: str
    seed: str
    method: str
    metric: str
    value: float


@dataclass(frozen=True)
class PairedValues:
    subject_ids: list[str]
    proposed_values: np.ndarray
    comparator_values: np.ndarray

    @property
    def differences(self) -> np.ndarray:
        return self.proposed_values - self.comparator_values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject-metrics", default="outputs/wbp_subject_metrics.csv")
    parser.add_argument("--output-csv", default="outputs/wbp_paired_sample_tests.csv")
    parser.add_argument("--output-tex", default=None)
    parser.add_argument(
        "--seed",
        default="all",
        help="Seed label to analyse. Use 'all' to pair every subject within every seed.",
    )
    return parser.parse_args()


def _normalise_row(row: dict[str, str]) -> dict[str, str]:
    return {key.strip(): value.strip() for key, value in row.items()}


def load_subject_metrics(path: Path) -> list[SubjectMetricRow]:
    rows: list[SubjectMetricRow] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            row = _normalise_row(raw_row)
            rows.append(
                SubjectMetricRow(
                    train_dataset=row["train_dataset"],
                    test_dataset=row["test_dataset"],
                    subject_id=row["subject_id"],
                    seed=row["seed"],
                    method=row["method"],
                    metric=row["metric"],
                    value=float(row["value"]),
                )
            )
    return rows


def paired_values(
    rows: Iterable[SubjectMetricRow],
    train_dataset: str,
    test_dataset: str,
    seed: str,
    metric: str,
    proposed_method: str,
    comparator_method: str,
) -> PairedValues:
    proposed: dict[str, float] = {}
    comparator: dict[str, float] = {}
    for row in rows:
        if (
            row.train_dataset != train_dataset
            or row.test_dataset != test_dataset
            or row.metric != metric
            or (seed != "all" and row.seed != seed)
        ):
            continue
        pair_id = f"{row.seed}:{row.subject_id}" if seed == "all" else row.subject_id
        if row.method == proposed_method:
            proposed[pair_id] = row.value
        elif row.method == comparator_method:
            comparator[pair_id] = row.value

    if not proposed or not comparator:
        raise ValueError(
            "missing comparison rows for "
            f"{proposed_method} vs {comparator_method}, train={train_dataset}, test={test_dataset}, "
            f"seed={seed}, metric={metric}"
        )
    proposed_subjects = set(proposed)
    comparator_subjects = set(comparator)
    if proposed_subjects != comparator_subjects:
        missing_proposed = sorted(comparator_subjects - proposed_subjects)
        missing_comparator = sorted(proposed_subjects - comparator_subjects)
        raise ValueError(
            "subject mismatch for "
            f"{proposed_method} vs {comparator_method}, train={train_dataset}, test={test_dataset}, "
            f"seed={seed}, metric={metric}: "
            f"missing_proposed={missing_proposed[:5]}, missing_comparator={missing_comparator[:5]}"
        )

    subject_ids = sorted(proposed_subjects)
    proposed_values = np.asarray([proposed[subject_id] for subject_id in subject_ids], dtype=float)
    comparator_values = np.asarray([comparator[subject_id] for subject_id in subject_ids], dtype=float)
    if not np.isfinite(proposed_values).all() or not np.isfinite(comparator_values).all():
        raise ValueError(
            "non-finite paired value for "
            f"{proposed_method} vs {comparator_method}, train={train_dataset}, test={test_dataset}, "
            f"seed={seed}, metric={metric}"
        )
    return PairedValues(subject_ids, proposed_values, comparator_values)


def holm_adjust(p_values: Iterable[float]) -> list[float]:
    values = list(p_values)
    adjusted = [math.nan] * len(values)
    finite = [(index, value) for index, value in enumerate(values) if math.isfinite(value)]
    finite.sort(key=lambda item: item[1])
    running_max = 0.0
    m = len(finite)
    for rank, (index, value) in enumerate(finite):
        corrected = min(1.0, (m - rank) * value)
        running_max = max(running_max, corrected)
        adjusted[index] = running_max
    return adjusted


def significance_marker(p_value: float) -> str:
    if not math.isfinite(p_value) or p_value >= 0.05:
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    return "*"


def format_float(value: float) -> str:
    if not math.isfinite(value):
        return "nan"
    return f"{value:.10g}"


def generate_test_rows(subject_rows: list[SubjectMetricRow], seed: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for proposed_method, comparator_method in PRIMARY_COMPARISONS:
        comparison = f"{proposed_method} vs {comparator_method}"
        for train_dataset in TRAIN_DATASETS:
            for test_dataset in TEST_DATASETS:
                for metric in PRIMARY_METRICS:
                    paired = paired_values(
                        subject_rows,
                        train_dataset,
                        test_dataset,
                        seed,
                        metric,
                        proposed_method,
                        comparator_method,
                    )
                    if len(paired.subject_ids) < 2:
                        raise ValueError(
                            f"at least two paired subjects are required for {comparison}, "
                            f"train={train_dataset}, test={test_dataset}, metric={metric}"
                        )
                    differences = paired.differences
                    result = stats.ttest_rel(paired.proposed_values, paired.comparator_values, alternative="two-sided")
                    rows.append(
                        {
                            "comparison": comparison,
                            "train_dataset": train_dataset,
                            "test_dataset": test_dataset,
                            "metric": metric,
                            "n_subjects": str(len(paired.subject_ids)),
                            "mean_difference": format_float(float(np.mean(differences))),
                            "median_difference": format_float(float(np.median(differences))),
                            "test_statistic": format_float(float(result.statistic)),
                            "p_value_raw": format_float(float(result.pvalue)),
                            "p_value_holm": "",
                            "correction_family_size": "",
                            "significance_marker": "",
                        }
                    )

    adjusted = holm_adjust(float(row["p_value_raw"]) for row in rows)
    family_size = str(len(rows))
    for row, p_value_holm in zip(rows, adjusted):
        row["p_value_holm"] = format_float(p_value_holm)
        row["correction_family_size"] = family_size
        row["significance_marker"] = significance_marker(p_value_holm)
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def latex_escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(char, char) for char in value)


def format_p_value(value: str) -> str:
    p_value = float(value)
    if not math.isfinite(p_value):
        return "nan"
    if p_value < 0.001:
        return r"\(<0.001\)"
    return f"{p_value:.3f}"


def format_comparison_for_latex(value: str) -> str:
    proposed_method, comparator_method = value.split(" vs ")
    return f"{METHOD_LATEX[proposed_method]} vs {METHOD_LATEX[comparator_method]}"


def write_latex(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Paired-sample WBP statistical tests on matched test subjects. Raw p-values come from two-sided paired t-tests; adjusted p-values use Holm-Bonferroni correction across all predefined WBP headline comparisons.}",
        r"\label{tab:wbp_paired_sample_tests}",
        r"\small",
        r"\begin{tabular}{llllrrrrr}",
        r"\toprule",
        r"Comparison & Train & Test & Metric & $n$ & Mean $\Delta$ & Median $\Delta$ & Raw $p$ & Holm $p$ \\",
        r"\midrule",
    ]
    for row in rows:
        marker = row["significance_marker"]
        holm_p = format_p_value(row["p_value_holm"])
        if marker:
            holm_p = f"{holm_p}{marker}"
        lines.append(
            " & ".join(
                [
                    format_comparison_for_latex(row["comparison"]),
                    latex_escape(row["train_dataset"]),
                    latex_escape(row["test_dataset"]),
                    latex_escape(row["metric"]),
                    row["n_subjects"],
                    f"{float(row['mean_difference']):.4f}",
                    f"{float(row['median_difference']):.4f}",
                    format_p_value(row["p_value_raw"]),
                    holm_p,
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{0.5em}",
            r"\parbox{\linewidth}{\footnotesize $\Delta$ is proposed method minus comparator. Significance markers use Holm-adjusted p-values: * $p<0.05$, ** $p<0.01$, *** $p<0.001$.}",
            r"\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    subject_rows = load_subject_metrics(Path(args.subject_metrics).expanduser())
    rows = generate_test_rows(subject_rows, args.seed)
    output_csv = Path(args.output_csv).expanduser()
    write_csv(output_csv, rows)
    print(f"wrote {output_csv}")
    if args.output_tex:
        output_tex = Path(args.output_tex).expanduser()
        write_latex(output_tex, rows)
        print(f"wrote {output_tex}")
    print("done")


if __name__ == "__main__":
    main()
