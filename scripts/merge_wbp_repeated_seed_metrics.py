#!/usr/bin/env python3
"""Merge WBP subject metrics generated for repeated random seeds."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


SUBJECT_FIELDS = ["train_dataset", "test_dataset", "subject_id", "seed", "method", "metric", "value"]
CLASS_FIELDS = ["train_dataset", "test_dataset", "subject_id", "seed", "method", "class_name", "metric", "value"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/repeated_runs")
    parser.add_argument("--seeds", default="0,1", help="Comma-separated seed labels to merge.")
    parser.add_argument("--subject-output", default=None)
    parser.add_argument("--class-output", default=None)
    return parser.parse_args()


def parse_seeds(value: str) -> list[str]:
    seeds = [item.strip() for item in value.split(",") if item.strip()]
    if not seeds:
        raise ValueError("at least one seed is required")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seed labels are not allowed: {seeds}")
    return seeds


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return [{key: value for key, value in row.items()} for row in csv.DictReader(f)]


def row_key(row: dict[str, str], fields: list[str]) -> tuple[str, ...]:
    return tuple(row[field] for field in fields if field != "seed" and field != "value")


def validate_seed_rows(rows: list[dict[str, str]], seed: str, fields: list[str], path: Path) -> set[tuple[str, ...]]:
    missing_fields = [field for field in fields if rows and field not in rows[0]]
    if missing_fields:
        raise ValueError(f"{path} is missing required columns: {missing_fields}")

    keys: set[tuple[str, ...]] = set()
    duplicates: list[tuple[str, ...]] = []
    wrong_seed_rows = [row.get("seed", "") for row in rows if row.get("seed") != seed]
    if wrong_seed_rows:
        raise ValueError(f"{path} contains rows not labeled seed={seed}: {sorted(set(wrong_seed_rows))}")

    for row in rows:
        key = row_key(row, fields)
        if key in keys:
            duplicates.append(key)
        keys.add(key)
    if duplicates:
        raise ValueError(f"{path} contains duplicate metric rows, first duplicates: {duplicates[:5]}")
    return keys


def validate_complete_seed_sets(seed_to_keys: dict[str, set[tuple[str, ...]]], label: str) -> None:
    reference_seed = next(iter(seed_to_keys))
    reference_keys = seed_to_keys[reference_seed]
    for seed, keys in seed_to_keys.items():
        missing = sorted(reference_keys - keys)
        extra = sorted(keys - reference_keys)
        if missing or extra:
            raise ValueError(
                f"incomplete {label} metrics for seed={seed} compared with seed={reference_seed}: "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )


def merge_seed_csvs(input_paths: dict[str, Path], fields: list[str], label: str) -> list[dict[str, str]]:
    merged_rows: list[dict[str, str]] = []
    seed_to_keys: dict[str, set[tuple[str, ...]]] = {}
    for seed, path in input_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"missing {label} metric CSV for seed={seed}: {path}")
        rows = read_csv(path)
        seed_to_keys[seed] = validate_seed_rows(rows, seed, fields, path)
        merged_rows.extend(rows)

    validate_complete_seed_sets(seed_to_keys, label)
    return sorted(merged_rows, key=lambda row: tuple(row[field] for field in fields))


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def merge_repeated_seed_metrics(
    output_dir: Path,
    seeds: list[str],
    subject_output: Path | None = None,
    class_output: Path | None = None,
) -> tuple[Path, Path]:
    subject_inputs = {seed: output_dir / f"wbp_subject_metrics_seed_{seed}.csv" for seed in seeds}
    class_inputs = {seed: output_dir / f"wbp_subject_class_metrics_seed_{seed}.csv" for seed in seeds}
    subject_rows = merge_seed_csvs(subject_inputs, SUBJECT_FIELDS, "subject")
    class_rows = merge_seed_csvs(class_inputs, CLASS_FIELDS, "class")

    subject_output = subject_output or output_dir / "wbp_subject_metrics_repeated_seeds.csv"
    class_output = class_output or output_dir / "wbp_subject_class_metrics_repeated_seeds.csv"
    write_csv(subject_output, SUBJECT_FIELDS, subject_rows)
    write_csv(class_output, CLASS_FIELDS, class_rows)
    return subject_output, class_output


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser()
    subject_output = Path(args.subject_output).expanduser() if args.subject_output else None
    class_output = Path(args.class_output).expanduser() if args.class_output else None
    subject_csv, class_csv = merge_repeated_seed_metrics(
        output_dir=output_dir,
        seeds=parse_seeds(args.seeds),
        subject_output=subject_output,
        class_output=class_output,
    )
    print(f"wrote {subject_csv}")
    print(f"wrote {class_csv}")
    print("done")


if __name__ == "__main__":
    main()
