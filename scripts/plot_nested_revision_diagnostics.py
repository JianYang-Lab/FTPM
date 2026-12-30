#!/usr/bin/env python3
"""Plot reviewer-safe Figure 2 performance and tuning diagnostics.

This script deliberately separates reported predictive performance from model
selection. The performance panel uses outer-fold held-out metrics. Method
comparisons likewise use outer-fold metrics. Hyperparameter panels use
inner-validation metrics only; outer-test performance is never used for model
selection or tuning displays.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HORIZON_COLUMN = re.compile(r"^AUC_([0-9]+(?:\.[0-9]+)?)yr$")
COLORS = {
    1.0: "#F8766D",
    3.0: "#00BA38",
    5.0: "#619CFF",
    10.0: "#C77CFF",
    15.0: "#D89000",
}


def parse_horizons(value: str) -> list[float]:
    horizons = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not horizons or any(item <= 0 for item in horizons):
        raise argparse.ArgumentTypeError("horizons must be positive numbers")
    if horizons != sorted(set(horizons)):
        raise argparse.ArgumentTypeError("horizons must be unique and increasing")
    return horizons


def auc_column(horizon: float) -> str:
    return f"AUC_{float(horizon)}yr"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot nested-CV Figure 2 performance and tuning panels."
    )
    parser.add_argument(
        "--performance-result-dir",
        help=(
            "Optional nested-CV result directory containing "
            "outer_fold_metrics.csv (performance summary panel)."
        ),
    )
    parser.add_argument(
        "--method-metrics",
        help=(
            "Optional CSV for panel d. Use either wide outer-fold rows "
            "(method, outer_fold, AUC_1.0yr, ...) or long rows "
            "(method, outer_fold, horizon_years, auc)."
        ),
    )
    parser.add_argument(
        "--batch-result-dir",
        help="Nested-CV result directory containing more than one batch size (panel e).",
    )
    parser.add_argument(
        "--freeze-result-dir",
        help="Nested-CV result directory containing frozen-layer candidates (panel f).",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--method-horizons", type=parse_horizons, default=parse_horizons("1,3,5")
    )
    parser.add_argument(
        "--tuning-horizons", type=parse_horizons, default=parse_horizons("3,5")
    )
    parser.add_argument(
        "--performance-horizons",
        type=parse_horizons,
        default=parse_horizons("1,3,5,10,15"),
    )
    return parser


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)
    ax.set_axisbelow(True)


def read_outer_performance(
    result_dir: Path, horizons: Iterable[float]
) -> tuple[pd.DataFrame, list[str], list[str]]:
    path = result_dir / "outer_fold_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    table = pd.read_csv(path)
    if "outer_fold" not in table.columns:
        raise ValueError(f"{path} is missing outer_fold")
    if table["outer_fold"].duplicated().any():
        raise ValueError(f"{path} contains duplicate outer_fold values")
    columns = ["c_index", *[auc_column(horizon) for horizon in horizons]]
    missing = set(columns) - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    labels = ["C-index", *[f"AUC\n{horizon:g} y" for horizon in horizons]]
    return table[["outer_fold", *columns]].copy(), columns, labels


def plot_outer_performance(
    result_dir: Path, output_path: Path, horizons: list[float]
) -> None:
    table, columns, labels = read_outer_performance(result_dir, horizons)
    values = table[columns].apply(pd.to_numeric, errors="coerce")
    summary = pd.DataFrame(
        {
            "metric": labels,
            "n_outer_folds": values.notna().sum(axis=0).to_numpy(dtype=int),
            "mean": values.mean(axis=0).to_numpy(dtype=float),
            "sd": values.std(axis=0, ddof=1).to_numpy(dtype=float),
        }
    )
    x = np.arange(len(columns), dtype=float)
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    offsets = np.linspace(-0.12, 0.12, len(table)) if len(table) > 1 else np.zeros(1)
    for row_position, (_, row) in enumerate(values.iterrows()):
        ax.scatter(
            x + offsets[row_position],
            row.to_numpy(dtype=float),
            color="#9A9A9A",
            s=28,
            alpha=0.75,
            zorder=2,
        )
    ax.errorbar(
        x,
        summary["mean"].to_numpy(dtype=float),
        yerr=summary["sd"].fillna(0).to_numpy(dtype=float),
        fmt="o",
        markersize=7,
        linewidth=2,
        capsize=4,
        color="#1F78B4",
        label="Mean ± SD",
        zorder=3,
    )
    ax.axhline(0.5, color="#777777", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Outer-fold held-out performance")
    ax.set_title("Nested-CV predictive performance")
    ax.legend(frameon=False)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    summary.to_csv(output_path.with_suffix(".csv"), index=False)


def read_method_metrics(path: Path, horizons: Iterable[float]) -> pd.DataFrame:
    table = pd.read_csv(path)
    required = {"method", "outer_fold"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"method metrics missing columns: {sorted(missing)}")
    if {"horizon_years", "auc"} <= set(table.columns):
        long = table[["method", "outer_fold", "horizon_years", "auc"]].copy()
        long["horizon_years"] = long["horizon_years"].astype(float)
    else:
        rows: list[pd.DataFrame] = []
        for horizon in horizons:
            column = auc_column(horizon)
            if column not in table.columns:
                raise ValueError(f"method metrics missing requested column: {column}")
            part = table[["method", "outer_fold", column]].rename(
                columns={column: "auc"}
            )
            part["horizon_years"] = horizon
            rows.append(part)
        long = pd.concat(rows, ignore_index=True)
    long = long[long["horizon_years"].isin(list(horizons))].copy()
    if long.empty or long["auc"].isna().all():
        raise ValueError("method metrics contain no requested finite AUC values")
    return long


def plot_method_comparison(path: Path, output_path: Path, horizons: list[float]) -> None:
    long = read_method_metrics(path, horizons)
    method_order = list(dict.fromkeys(long["method"].astype(str)))
    summary = (
        long.groupby(["method", "horizon_years"], sort=False)["auc"]
        .agg(mean="mean", sd="std", n="count")
        .reset_index()
    )
    x = np.arange(len(method_order), dtype=float)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for horizon in horizons:
        lookup = summary[summary["horizon_years"] == horizon].set_index("method")
        means = np.array([lookup.loc[item, "mean"] for item in method_order])
        errors = np.array(
            [lookup.loc[item, "sd"] if item in lookup.index else np.nan for item in method_order]
        )
        ax.errorbar(
            x,
            means,
            yerr=np.nan_to_num(errors),
            marker="o",
            linewidth=2,
            capsize=3,
            color=COLORS.get(float(horizon)),
            label=f"{horizon:g} years",
        )
    ax.axhline(0.5, color="#777777", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(method_order, rotation=30, ha="right")
    ax.set_ylabel("Outer-fold time-dependent AUC")
    ax.set_xlabel("Methods")
    ax.set_title("Nested-CV predictive performance")
    ax.legend(frameon=False)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    summary.to_csv(output_path.with_suffix(".csv"), index=False)


def load_tuning_tables(result_dir: Path) -> pd.DataFrame:
    tables: list[pd.DataFrame] = []
    for path in sorted(result_dir.glob("outer_fold_*/tuning_results.csv")):
        table = pd.read_csv(path)
        if "outer_fold" not in table.columns:
            table["outer_fold"] = int(path.parent.name.rsplit("_", 1)[1])
        table["_outer_dir"] = str(path.parent)
        tables.append(table)
    if not tables:
        raise FileNotFoundError(f"no outer_fold_*/tuning_results.csv under {result_dir}")
    combined = pd.concat(tables, ignore_index=True)
    required = {
        "outer_fold",
        "candidate",
        "batch_size",
        "freeze_layers",
        "mean_inner_auc",
    }
    missing = required - set(combined.columns)
    if missing:
        raise ValueError(f"tuning tables missing columns: {sorted(missing)}")
    return combined


def select_within_level(table: pd.DataFrame, level: str) -> pd.DataFrame:
    """Select the other jointly tuned parameters using inner validation only."""

    ordered = table.sort_values(
        ["outer_fold", level, "mean_inner_auc", "freeze_layers", "batch_size"],
        ascending=[True, True, False, True, True],
    )
    return ordered.groupby(["outer_fold", level], as_index=False).first()


def read_candidate_horizon_auc(row: pd.Series, horizons: list[float]) -> dict[float, float]:
    metrics_path = (
        Path(str(row["_outer_dir"]))
        / "candidates"
        / str(row["candidate"])
        / "inner_fold_metrics.csv"
    )
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"missing {metrics_path}; per-horizon inner-validation AUC is required"
        )
    metrics = pd.read_csv(metrics_path)
    values: dict[float, float] = {}
    for horizon in horizons:
        column = auc_column(horizon)
        if column not in metrics.columns:
            raise ValueError(f"{metrics_path} is missing {column}")
        finite = pd.to_numeric(metrics[column], errors="coerce")
        values[horizon] = float(finite[np.isfinite(finite)].mean())
    return values


def tuning_long_table(
    result_dir: Path, level: str, horizons: list[float]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    combined = load_tuning_tables(result_dir)
    n_levels = combined[level].nunique()
    if n_levels < 2:
        raise ValueError(
            f"{result_dir} contains only one {level} value; panel requires at least two"
        )
    chosen = select_within_level(combined, level)
    records: list[dict[str, float | int | str]] = []
    for _, row in chosen.iterrows():
        horizon_values = read_candidate_horizon_auc(row, horizons)
        for horizon, value in horizon_values.items():
            records.append(
                {
                    "outer_fold": int(row["outer_fold"]),
                    level: float(row[level]),
                    "horizon_years": horizon,
                    "inner_auc": value,
                    "candidate": str(row["candidate"]),
                }
            )
    long = pd.DataFrame(records)
    summary = (
        long.groupby([level, "horizon_years"])["inner_auc"]
        .agg(mean="mean", sd="std", n_outer_training_sets="count")
        .reset_index()
        .sort_values(["horizon_years", level])
    )
    return long, summary


def plot_tuning_panel(
    result_dir: Path,
    output_path: Path,
    level: str,
    horizons: list[float],
) -> None:
    long, summary = tuning_long_table(result_dir, level, horizons)
    label = "Batch size" if level == "batch_size" else "Frozen Transformer layers"
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    for horizon in horizons:
        part = summary[summary["horizon_years"] == horizon].sort_values(level)
        ax.errorbar(
            part[level].to_numpy(dtype=float),
            part["mean"].to_numpy(dtype=float),
            yerr=part["sd"].fillna(0).to_numpy(dtype=float),
            marker="o",
            linewidth=2,
            capsize=3,
            color=COLORS.get(float(horizon)),
            label=f"{horizon:g} years",
        )
    ax.axhline(0.5, color="#777777", linestyle="--", linewidth=1)
    ax.set_xlabel(label)
    ax.set_ylabel("Mean inner-validation time-dependent AUC")
    ax.set_title(f"Nested inner-CV tuning: {label.lower()}")
    ax.legend(frameon=False)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    summary.to_csv(output_path.with_suffix(".csv"), index=False)
    long.to_csv(output_path.with_name(output_path.stem + "_selected_candidates.csv"), index=False)


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    made = 0
    if args.performance_result_dir:
        plot_outer_performance(
            Path(args.performance_result_dir).resolve(),
            out_dir / "Figure2c_outer_fold_performance.pdf",
            args.performance_horizons,
        )
        made += 1
    if args.method_metrics:
        plot_method_comparison(
            Path(args.method_metrics).resolve(),
            out_dir / "Figure2d_method_comparison.pdf",
            args.method_horizons,
        )
        made += 1
    if args.batch_result_dir:
        plot_tuning_panel(
            Path(args.batch_result_dir).resolve(),
            out_dir / "Figure2e_batch_size_inner_cv.pdf",
            "batch_size",
            args.tuning_horizons,
        )
        made += 1
    if args.freeze_result_dir:
        plot_tuning_panel(
            Path(args.freeze_result_dir).resolve(),
            out_dir / "Figure2f_freeze_layers_inner_cv.pdf",
            "freeze_layers",
            args.tuning_horizons,
        )
        made += 1
    if made == 0:
        raise ValueError(
            "provide at least one of --performance-result-dir, --method-metrics, "
            "--batch-result-dir, or --freeze-result-dir"
        )


if __name__ == "__main__":
    main()
