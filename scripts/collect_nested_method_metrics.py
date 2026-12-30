#!/usr/bin/env python3
"""Collect comparable outer-fold metric tables for Figure 2d."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_run(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--run must have the form LABEL=RESULT_DIR")
    label, directory = value.split("=", 1)
    if not label.strip() or not directory.strip():
        raise argparse.ArgumentTypeError("--run label and directory cannot be empty")
    return label.strip(), Path(directory).expanduser().resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Combine nested-CV outer_fold_metrics.csv files by method."
    )
    parser.add_argument(
        "--run",
        action="append",
        type=parse_run,
        required=True,
        help="Repeat as LABEL=RESULT_DIR; each directory needs outer_fold_metrics.csv.",
    )
    parser.add_argument("--out", required=True)
    return parser


def collect(runs: list[tuple[str, Path]]) -> pd.DataFrame:
    tables: list[pd.DataFrame] = []
    reference_folds: set[int] | None = None
    metric_columns: set[str] | None = None
    for label, directory in runs:
        path = directory / "outer_fold_metrics.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        table = pd.read_csv(path)
        if "outer_fold" not in table.columns:
            raise ValueError(f"{path} is missing outer_fold")
        if table["outer_fold"].duplicated().any():
            raise ValueError(f"{path} contains duplicate outer_fold values")
        folds = set(table["outer_fold"].astype(int))
        current_metrics = {
            column
            for column in table.columns
            if column == "c_index" or column.startswith("AUC_")
        }
        if reference_folds is None:
            reference_folds = folds
            metric_columns = current_metrics
        elif folds != reference_folds:
            raise ValueError(
                f"outer folds for {label} differ: {sorted(folds)} versus "
                f"{sorted(reference_folds)}"
            )
        elif current_metrics != metric_columns:
            raise ValueError(
                f"metric columns for {label} differ: {sorted(current_metrics)} versus "
                f"{sorted(metric_columns or set())}"
            )
        selected = table[["outer_fold", *sorted(current_metrics)]].copy()
        selected.insert(0, "method", label)
        tables.append(selected)
    if not tables:
        raise ValueError("at least one run is required")
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    args = build_parser().parse_args()
    output = Path(args.out).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    collect(args.run).to_csv(output, index=False)


if __name__ == "__main__":
    main()
