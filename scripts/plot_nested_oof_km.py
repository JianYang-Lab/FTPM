#!/usr/bin/env python3
"""Plot KM curves from preassigned nested-CV held-out risk groups."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test


def parse_years(value: str) -> list[float]:
    years = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not years or any(year <= 0 for year in years):
        raise argparse.ArgumentTypeError(
            "display years must be a comma-separated list of positive values"
        )
    if years != sorted(set(years)):
        raise argparse.ArgumentTypeError(
            "display years must be unique and in increasing order"
        )
    return years


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot held-out KM groups without recomputing a full-cohort median."
        )
    )
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", default="Nested-CV held-out survival")
    parser.add_argument(
        "--max-years",
        type=float,
        default=15.0,
        help=(
            "Display-only x-axis maximum (default: 15 years). The log-rank "
            "test still uses complete follow-up."
        ),
    )
    parser.add_argument(
        "--display-years",
        type=parse_years,
        default=parse_years("1,3,5,10,15"),
        help=(
            "Comma-separated x-axis and at-risk-table time points "
            "(default: 1,3,5,10,15)."
        ),
    )
    parser.add_argument(
        "--tuning-figure",
        help=(
            "Optional PDF path for the nested inner-CV tuning plot. With one "
            "fixed batch size, this plots frozen-layer performance by outer "
            "training set; with multiple batch sizes, it plots a heatmap."
        ),
    )
    return parser


def add_at_risk_table(
    ax, predictions: pd.DataFrame, display_years: Sequence[float]
) -> None:
    """Draw an aligned risk table without relying on Matplotlib's set_ticks API.

    Some lifelines releases call ``set_xticks(positions, labels)``, which is
    incompatible with the older Matplotlib version on the analysis cluster.
    Drawing the counts directly also guarantees that the table uses exactly
    the prespecified 1/3/5/10/15-year display points.
    """

    groups = (("High risk", "#E7B800"), ("Low risk", "#2E9FDF"))
    x_transform = ax.get_xaxis_transform()
    ax.text(
        -0.03,
        -0.17,
        "At risk",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontweight="bold",
        clip_on=False,
    )
    for row_index, (group, color) in enumerate(groups):
        y_position = -0.24 - 0.075 * row_index
        subset = predictions[predictions["risk_group"] == group]
        ax.text(
            -0.03,
            y_position,
            group,
            transform=ax.transAxes,
            ha="right",
            va="center",
            color=color,
            clip_on=False,
        )
        for year in display_years:
            count = int((subset["time_years"] >= year).sum())
            ax.text(
                year,
                y_position,
                str(count),
                transform=x_transform,
                ha="center",
                va="center",
                clip_on=False,
            )


def plot_tuning_heatmap(result_dir: Path, output_path: Path) -> None:
    tables = []
    for path in sorted(result_dir.glob("outer_fold_*/tuning_results.csv")):
        tables.append(pd.read_csv(path))
    if not tables:
        raise FileNotFoundError(f"no outer-fold tuning results under {result_dir}")
    combined = pd.concat(tables, ignore_index=True)
    batch_sizes = sorted(combined["batch_size"].dropna().unique())
    if len(batch_sizes) == 1:
        batch_size = int(batch_sizes[0])
        if "pooling" in combined.columns:
            colors = {"mean": "#2C7FB8", "attention": "#D95F0E"}
            fig, ax = plt.subplots(figsize=(6.4, 4.6))
            for pooling, pooling_table in combined.groupby("pooling", sort=True):
                pooling_summary = (
                    pooling_table.groupby("freeze_layers")["mean_inner_auc"]
                    .agg(mean="mean", std="std")
                    .reset_index()
                    .sort_values("freeze_layers")
                )
                ax.errorbar(
                    pooling_summary["freeze_layers"].to_numpy(dtype=float),
                    pooling_summary["mean"].to_numpy(dtype=float),
                    yerr=pooling_summary["std"].fillna(0).to_numpy(dtype=float),
                    color=colors.get(str(pooling)),
                    marker="o",
                    linewidth=2,
                    capsize=3,
                    label=f"{pooling} pooling: mean +/- SD",
                )
            ax.set_xlabel("Frozen Transformer layers")
            ax.set_ylabel("Mean inner-validation survival AUC")
            ax.set_title(
                f"Inner-CV pooling and layer tuning (batch size {batch_size})"
            )
            ax.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            fig.savefig(output_path)
            plt.close(fig)
            return
        summary = (
            combined.groupby("freeze_layers")["mean_inner_auc"]
            .agg(mean="mean", std="std")
            .reset_index()
            .sort_values("freeze_layers")
        )
        fig, ax = plt.subplots(figsize=(5.8, 4.4))
        for outer_fold, fold_table in combined.groupby("outer_fold"):
            fold_table = fold_table.sort_values("freeze_layers")
            freeze_values = fold_table["freeze_layers"].to_numpy(dtype=float)
            auc_values = fold_table["mean_inner_auc"].to_numpy(dtype=float)
            ax.plot(
                freeze_values,
                auc_values,
                color="#B3B3B3",
                linewidth=0.8,
                alpha=0.7,
            )
            ax.scatter(
                freeze_values,
                auc_values,
                color="#8C8C8C",
                s=16,
                alpha=0.7,
            )
        ax.errorbar(
            summary["freeze_layers"].to_numpy(dtype=float),
            summary["mean"].to_numpy(dtype=float),
            yerr=summary["std"].fillna(0).to_numpy(dtype=float),
            color="#2C7FB8",
            marker="o",
            linewidth=2,
            capsize=3,
            label="Mean +/- SD across outer-training sets",
        )
        ax.set_xlabel("Frozen Transformer layers")
        ax.set_ylabel("Mean inner-validation survival AUC")
        ax.set_title(f"Inner-CV tuning (batch size fixed at {batch_size})")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)
        return

    heatmap = combined.pivot_table(
        index="freeze_layers",
        columns="batch_size",
        values="mean_inner_auc",
        aggfunc="mean",
    ).sort_index().sort_index(axis=1)
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    image = ax.imshow(heatmap.to_numpy(), cmap="viridis", aspect="auto")
    ax.set_xticks(np.arange(len(heatmap.columns)))
    ax.set_xticklabels(heatmap.columns)
    ax.set_yticks(np.arange(len(heatmap.index)))
    ax.set_yticklabels(heatmap.index)
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Frozen Transformer layers")
    ax.set_title("Inner-CV tuning AUC (outer-test folds excluded)")
    for row in range(heatmap.shape[0]):
        for column in range(heatmap.shape[1]):
            value = heatmap.iloc[row, column]
            if np.isfinite(value):
                ax.text(column, row, f"{value:.3f}", ha="center", va="center", color="white")
    fig.colorbar(image, ax=ax, label="Mean inner-validation survival AUC")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def fold_stratified_logrank(predictions: pd.DataFrame) -> dict[str, float]:
    """Mantel-Haenszel log-rank test stratified by outer validation fold."""

    observed_minus_expected = 0.0
    variance = 0.0
    for _, fold in predictions.groupby("outer_fold", sort=True):
        time = fold["time_days"].to_numpy(dtype=float)
        event = fold["event"].to_numpy(dtype=int)
        high = (fold["risk_group"].astype(str) == "High risk").to_numpy()
        for event_time in np.unique(time[event == 1]):
            at_risk = time >= event_time
            deaths = (time == event_time) & (event == 1)
            n_total = int(at_risk.sum())
            n_high = int((at_risk & high).sum())
            d_total = int(deaths.sum())
            d_high = int((deaths & high).sum())
            if n_total <= 1 or d_total == 0:
                continue
            observed_minus_expected += d_high - d_total * n_high / n_total
            variance += (
                n_high
                * (n_total - n_high)
                * d_total
                * (n_total - d_total)
                / (n_total * n_total * (n_total - 1))
            )
    if variance <= 0:
        raise ValueError("fold-stratified log-rank variance is zero")
    chi_square = observed_minus_expected**2 / variance
    p_value = math.erfc(math.sqrt(chi_square / 2.0))
    return {
        "observed_minus_expected": float(observed_minus_expected),
        "variance": float(variance),
        "chi_square": float(chi_square),
        "p_value": float(p_value),
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    result_dir = Path(args.result_dir).resolve()
    predictions = pd.read_csv(result_dir / "nested_oof_predictions.csv")
    required = {"sample_id", "time_days", "event", "risk_group", "outer_fold"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"nested predictions missing columns: {sorted(missing)}")
    allowed = {"High risk", "Low risk"}
    observed = set(predictions["risk_group"].dropna())
    if not observed <= allowed:
        raise ValueError(f"unexpected risk groups: {sorted(observed - allowed)}")
    if predictions["sample_id"].astype(str).duplicated().any():
        raise ValueError("nested predictions contain duplicate sample IDs")

    predictions["time_years"] = predictions["time_days"].astype(float) / 365.25
    high = predictions[predictions["risk_group"] == "High risk"]
    low = predictions[predictions["risk_group"] == "Low risk"]
    if high.empty or low.empty:
        raise ValueError("both held-out risk groups are required")
    test = logrank_test(
        high["time_years"],
        low["time_years"],
        high["event"].astype(int),
        low["event"].astype(int),
    )
    stratified_test = fold_stratified_logrank(predictions)

    output_path = Path(args.out).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Leave enough room for the aligned at-risk table below the x-axis.
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    for group, color in (("High risk", "#E7B800"), ("Low risk", "#2E9FDF")):
        subset = predictions[predictions["risk_group"] == group]
        kmf = KaplanMeierFitter()
        kmf.fit(subset["time_years"], subset["event"].astype(int), label=group)
        kmf.plot_survival_function(
            ax=ax,
            ci_show=True,
            ci_alpha=0.12,
            color=color,
        )
    ax.text(
        0.04,
        0.06,
        f"fold-stratified log-rank p = {stratified_test['p_value']:.3g}",
        transform=ax.transAxes,
    )
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Survival probability")
    ax.set_title(args.title)
    ax.legend(frameon=False)
    if args.max_years is not None:
        if args.max_years <= 0:
            raise ValueError("--max-years must be positive")
        ax.set_xlim(0, args.max_years)
    display_years = [
        year
        for year in args.display_years
        if args.max_years is None or year <= args.max_years
    ]
    if not display_years:
        raise ValueError("no --display-years fall within --max-years")
    ax.set_xticks(display_years)
    ax.set_xticklabels([f"{year:g}" for year in display_years])
    add_at_risk_table(ax, predictions, display_years)
    fig.subplots_adjust(left=0.22, right=0.97, bottom=0.32, top=0.88)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    statistics = {
        "n": len(predictions),
        "n_high": len(high),
        "n_low": len(low),
        "logrank_p": float(stratified_test["p_value"]),
        "logrank_p_fold_stratified": float(stratified_test["p_value"]),
        "logrank_chi_square_fold_stratified": float(
            stratified_test["chi_square"]
        ),
        "logrank_p_unstratified_secondary": float(test.p_value),
        "logrank_primary_test": "Mantel-Haenszel log-rank stratified by outer fold",
        "cutpoint": "outer-training-fold median; no pooled-cohort median was computed",
        "confidence_intervals": "Kaplan-Meier 95% confidence intervals",
        "display_max_years": args.max_years,
        "display_years": args.display_years,
        "logrank_followup": "complete follow-up regardless of display_max_years",
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(statistics, indent=2) + "\n"
    )
    if args.tuning_figure:
        tuning_path = Path(args.tuning_figure).resolve()
        tuning_path.parent.mkdir(parents=True, exist_ok=True)
        plot_tuning_heatmap(result_dir, tuning_path)


if __name__ == "__main__":
    main()
