#!/usr/bin/env python3
"""Plot five fold-specific tuning heatmaps and a final-candidate comparison.

The heatmaps use inner-CV tuning scores only.  For the lower panel, each of
the fold-winning configurations is evaluated by its mean inner-CV score
across *all* outer-training folds; scores from different single folds are not
compared as though they came from the same validation sample.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


REQUIRED_TUNING_COLUMNS = {
    "outer_fold",
    "batch_size",
    "freeze_layers",
    "mean_inner_auc",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-dir",
        required=True,
        help="Merged nested-CV directory containing outer_fold_*/tuning_results.csv.",
    )
    parser.add_argument("--out", required=True, help="Output PDF path.")
    parser.add_argument(
        "--final-batch-size",
        type=int,
        default=8,
        help="Final refit batch size to highlight (default: 8).",
    )
    parser.add_argument(
        "--final-freeze-layers",
        type=int,
        default=3,
        help="Final refit frozen-layer count to highlight (default: 3).",
    )
    parser.add_argument(
        "--title",
        default="Nested-CV hyperparameter selection",
        help="Overall figure title.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_tuning(result_dir: Path) -> pd.DataFrame:
    tables: list[pd.DataFrame] = []
    for path in sorted(result_dir.glob("outer_fold_*/tuning_results.csv")):
        table = pd.read_csv(path)
        if "outer_fold" not in table.columns:
            table["outer_fold"] = int(path.parent.name.rsplit("_", 1)[1])
        missing = REQUIRED_TUNING_COLUMNS - set(table.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        tables.append(table)
    if not tables:
        raise FileNotFoundError(
            f"no outer_fold_*/tuning_results.csv files under {result_dir}"
        )
    tuning = pd.concat(tables, ignore_index=True)
    for column in ("outer_fold", "batch_size", "freeze_layers", "mean_inner_auc"):
        tuning[column] = pd.to_numeric(tuning[column], errors="coerce")
    if tuning[list(REQUIRED_TUNING_COLUMNS)].isna().any().any():
        raise ValueError("tuning table contains missing or non-numeric required values")
    keys = ["outer_fold", "batch_size", "freeze_layers"]
    if tuning.duplicated(keys).any():
        duplicated = tuning.loc[tuning.duplicated(keys, keep=False), keys]
        raise ValueError(f"duplicate fold/batch/layer rows:\n{duplicated.head()}")
    return tuning


def select_fold_winners(tuning: pd.DataFrame) -> pd.DataFrame:
    # Match the training/merge scripts: highest score, then fewer frozen layers,
    # then smaller batch size as deterministic tie breakers.
    winners = (
        tuning.sort_values(
            ["outer_fold", "mean_inner_auc", "freeze_layers", "batch_size"],
            ascending=[True, False, True, True],
        )
        .drop_duplicates("outer_fold")
        .sort_values("outer_fold")
        .reset_index(drop=True)
    )
    return winners[["outer_fold", "batch_size", "freeze_layers", "mean_inner_auc"]]


def validate_complete_grid(tuning: pd.DataFrame) -> tuple[list[int], list[int], list[int]]:
    folds = sorted(tuning.outer_fold.astype(int).unique())
    batches = sorted(tuning.batch_size.astype(int).unique())
    layers = sorted(tuning.freeze_layers.astype(int).unique())
    if len(folds) != 5:
        raise ValueError(f"expected five outer folds, found {folds}")
    expected = pd.MultiIndex.from_product(
        [folds, batches, layers], names=["outer_fold", "batch_size", "freeze_layers"]
    )
    observed = pd.MultiIndex.from_frame(
        tuning[["outer_fold", "batch_size", "freeze_layers"]].astype(int)
    )
    missing = expected.difference(observed)
    if len(missing):
        raise ValueError(f"incomplete tuning grid; first missing cells: {list(missing[:10])}")
    return folds, batches, layers


def candidate_summary(tuning: pd.DataFrame, winners: pd.DataFrame) -> pd.DataFrame:
    candidates = winners[["batch_size", "freeze_layers"]].drop_duplicates()
    rows: list[dict[str, float | int]] = []
    for candidate in candidates.itertuples(index=False):
        values = tuning[
            (tuning.batch_size.astype(int) == int(candidate.batch_size))
            & (tuning.freeze_layers.astype(int) == int(candidate.freeze_layers))
        ].sort_values("outer_fold")
        scores = values.mean_inner_auc.to_numpy(dtype=float)
        rows.append(
            {
                "batch_size": int(candidate.batch_size),
                "freeze_layers": int(candidate.freeze_layers),
                "n_outer_training_sets": len(scores),
                "mean_inner_auc": float(np.mean(scores)),
                "sd_inner_auc": float(np.std(scores, ddof=1)) if len(scores) > 1 else np.nan,
                "selected_in_outer_folds": int(
                    ((winners.batch_size == candidate.batch_size)
                     & (winners.freeze_layers == candidate.freeze_layers)).sum()
                ),
            }
        )
    # Preserve the order in which candidates first appear across outer folds.
    return pd.DataFrame(rows)


def draw_figure(
    tuning: pd.DataFrame,
    winners: pd.DataFrame,
    summary: pd.DataFrame,
    output_pdf: Path,
    final_batch: int,
    final_layer: int,
    title: str,
    dpi: int,
) -> None:
    folds, batches, layers = validate_complete_grid(tuning)
    final_match = (summary.batch_size == final_batch) & (
        summary.freeze_layers == final_layer
    )
    if not final_match.any():
        available = [
            f"BS{int(row.batch_size)}/L{int(row.freeze_layers)}"
            for row in summary.itertuples()
        ]
        raise ValueError(
            f"final BS{final_batch}/L{final_layer} is not among the five fold winners; "
            f"available candidates: {available}"
        )

    scores = tuning.mean_inner_auc.to_numpy(dtype=float)
    vmin, vmax = float(np.min(scores)), float(np.max(scores))
    if np.isclose(vmin, vmax):
        vmax = vmin + 1e-6
    white_red = LinearSegmentedColormap.from_list(
        "white_to_red", ["#FFFFFF", "#FEE5D9", "#FCAE91", "#FB6A4A", "#CB181D"]
    )

    # Horizontal 3+2+1 layout:
    # column 1 contains three heatmaps, column 2 contains two heatmaps, and
    # column 3 contains one full-height candidate-comparison panel.
    fig = plt.figure(figsize=(18.0, 12.0))
    grid = fig.add_gridspec(
        7, 3,
        width_ratios=[1.05, 1.05, 1.15],
        height_ratios=[1, 1, 1, 1, 1, 1, 0.12],
        hspace=0.95,
        wspace=0.38,
    )
    heatmap_positions = [
        grid[0:2, 0], grid[2:4, 0], grid[4:6, 0],
        grid[0:3, 1], grid[3:6, 1],
    ]
    image = None
    for position, fold in zip(heatmap_positions, folds):
        ax = fig.add_subplot(position)
        fold_table = tuning[tuning.outer_fold.astype(int) == fold]
        matrix = (
            fold_table.assign(
                batch_size=fold_table.batch_size.astype(int),
                freeze_layers=fold_table.freeze_layers.astype(int),
            )
            .pivot(index="batch_size", columns="freeze_layers", values="mean_inner_auc")
            .reindex(index=batches, columns=layers)
        )
        image = ax.imshow(
            matrix.to_numpy(dtype=float),
            cmap=white_red,
            vmin=vmin,
            vmax=vmax,
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_xticks(np.arange(len(layers)))
        ax.set_xticklabels(layers, fontsize=8)
        ax.set_yticks(np.arange(len(batches)))
        ax.set_yticklabels(batches, fontsize=9)
        ax.set_xlabel("Frozen layers", fontsize=10)
        ax.set_ylabel("Batch size", fontsize=10)
        winner = winners[winners.outer_fold.astype(int) == fold].iloc[0]
        winner_x = layers.index(int(winner.freeze_layers))
        winner_y = batches.index(int(winner.batch_size))
        for y, batch in enumerate(batches):
            for x, layer in enumerate(layers):
                value = float(matrix.loc[batch, layer])
                normalized = (value - vmin) / (vmax - vmin)
                ax.text(
                    x, y, f"{value:.3f}", ha="center", va="center",
                    fontsize=6.8, color="white" if normalized > 0.62 else "#333333",
                )
        ax.scatter(
            winner_x, winner_y - 0.27, marker="*", s=64,
            facecolor="#FFD92F", edgecolor="black", linewidth=1.0, zorder=4,
        )
        ax.add_patch(
            plt.Rectangle(
                (winner_x - 0.5, winner_y - 0.5), 1, 1,
                fill=False, edgecolor="black", linewidth=2.0, zorder=3,
            )
        )
        ax.set_title(
            f"Outer fold {fold}: BS{int(winner.batch_size)}/L{int(winner.freeze_layers)} "
            f"(AUC={winner.mean_inner_auc:.3f})",
            fontsize=11, fontweight="bold",
        )

    assert image is not None
    colorbar_axis = fig.add_subplot(grid[6, 0:2])
    colorbar = fig.colorbar(image, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_label("Mean inner-CV tuning AUC", fontsize=10)

    ax = fig.add_subplot(grid[0:7, 2])
    y = np.arange(len(summary))
    means = summary.mean_inner_auc.to_numpy(dtype=float)
    sds = summary.sd_inner_auc.to_numpy(dtype=float)
    colors = ["#CB181D" if match else "#BDBDBD" for match in final_match]
    # Draw separately because Matplotlib 3.7 does not accept a sequence of
    # colours through the errorbar ``ecolor`` argument.
    for position, (mean, sd, color) in enumerate(zip(means, sds, colors)):
        ax.errorbar(
            [mean], [position], xerr=[sd], fmt="none", ecolor=color,
            elinewidth=2.0, capsize=5, capthick=1.8, zorder=2,
        )
    ax.scatter(means, y, s=125, c=colors, edgecolor="black", linewidth=0.8, zorder=3)
    for position, row in enumerate(summary.itertuples()):
        label = f"{row.mean_inner_auc:.3f} ± {row.sd_inner_auc:.3f}"
        if int(row.batch_size) == final_batch and int(row.freeze_layers) == final_layer:
            label += "\nFinal refit choice"
        ax.annotate(
            label, (row.mean_inner_auc, position), xytext=(0, 11),
            textcoords="offset points", ha="center", va="bottom",
            fontsize=9, color="#A50F15" if colors[position] == "#CB181D" else "#333333",
            fontweight="bold" if colors[position] == "#CB181D" else "normal",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"BS{int(row.batch_size)} / L{int(row.freeze_layers)}" for row in summary.itertuples()],
        fontsize=10,
    )
    spread = max(0.025, float(np.nanmax(means + sds) - np.nanmin(means - sds)))
    ax.set_xlim(
        max(0.0, float(np.nanmin(means - sds)) - 0.15 * spread),
        min(1.0, float(np.nanmax(means + sds)) + 0.48 * spread),
    )
    ax.set_ylim(len(summary) - 0.5, -0.5)
    ax.axvline(0.5, color="#777777", linestyle="--", linewidth=1.1)
    ax.set_xlabel("Mean inner-CV AUC across outer-training sets")
    ax.set_ylabel("Fold-winning candidate configurations")
    ax.set_title(
        "Candidate comparison across all five outer-training sets",
        fontsize=12, fontweight="bold",
    )
    ax.grid(axis="x", color="#E5E5E5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.suptitle(title, fontsize=18, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.012,
        "Stars show fold-specific winners. The right panel compares each candidate "
        "using all outer-training sets; no outer-test metric is used.",
        ha="center", fontsize=10, color="#444444",
    )
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_pdf, bbox_inches="tight")
    fig.savefig(output_pdf.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    result_dir = Path(args.result_dir).resolve()
    output_pdf = Path(args.out).resolve()
    if output_pdf.suffix.lower() != ".pdf":
        raise ValueError("--out must end in .pdf")
    tuning = read_tuning(result_dir)
    validate_complete_grid(tuning)
    winners = select_fold_winners(tuning)
    summary = candidate_summary(tuning, winners)
    draw_figure(
        tuning,
        winners,
        summary,
        output_pdf,
        args.final_batch_size,
        args.final_freeze_layers,
        args.title,
        args.dpi,
    )
    winners.to_csv(output_pdf.with_name(output_pdf.stem + "_fold_winners.csv"), index=False)
    summary.to_csv(output_pdf.with_name(output_pdf.stem + "_candidate_summary.csv"), index=False)
    print(f"Wrote {output_pdf}")
    print(f"Wrote {output_pdf.with_suffix('.png')}")


if __name__ == "__main__":
    main()
