#!/usr/bin/env python3
"""Draw revised Figure 2 A-D from completed nested CV without retraining.

A: interpolated mean of outer-test cumulative/dynamic IPCW ROC curves.
   Censoring is fitted to the complementary outer-training survival records.
   Legend AUCs are the mean of the exact per-fold areas, not pooled OOF AUCs.
B: existing held-out KM plot with training-derived risk groups.
C: existing outer-fold metric summary (mean +/- SD and individual folds).
D: mean inner-CV tuning score, with outer-fold selection counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_nested_revision_diagnostics import (
    COLORS,
    load_tuning_tables,
    parse_horizons,
    plot_outer_performance,
)


def weighted_roc(time, event, risk, ipcw, horizon, tied_tol=1e-8):
    """Integrate a case-IPCW cumulative/dynamic ROC, grouping tied risks."""
    time, event, risk, ipcw = map(np.asarray, (time, event, risk, ipcw))
    cases = (time <= horizon) & event.astype(bool)
    controls = time > horizon
    if not cases.any() or not controls.any():
        raise ValueError("no cases or no controls at this horizon")
    if not np.isfinite(risk).all() or not np.isfinite(ipcw[cases]).all():
        raise ValueError("non-finite risk or case IPCW")
    if np.any(ipcw[cases] <= 0):
        raise ValueError("case IPCW must be positive")
    order = np.argsort(-risk, kind="mergesort")
    case_weights = cases[order] * ipcw[order]
    tpr = np.cumsum(case_weights) / case_weights.sum()
    fpr = np.cumsum(controls[order]) / controls.sum()
    # Retain the final point of each tied-risk block, as in survival AUC.
    keep = np.r_[np.abs(np.diff(risk[order])) > tied_tol, True]
    fpr, tpr = np.r_[0.0, fpr[keep]], np.r_[0.0, tpr[keep]]
    area = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    return fpr, tpr, area


def plot_roc(result_dir, output_dir, horizons):
    from sksurv.metrics import cumulative_dynamic_auc
    from sksurv.nonparametric import CensoringDistributionEstimator
    from sksurv.util import Surv

    predictions = pd.read_csv(result_dir / "nested_oof_predictions.csv")
    required = {"sample_id", "time_days", "event", "risk_scaled", "outer_fold"}
    if required - set(predictions.columns):
        raise ValueError(f"OOF columns missing: {sorted(required - set(predictions.columns))}")
    if predictions[list(required)].isna().any().any():
        raise ValueError("OOF fields contain missing values")
    if predictions.sample_id.astype(str).duplicated().any():
        raise ValueError("duplicate OOF sample IDs")
    if not set(predictions.event.unique()) <= {0, 1}:
        raise ValueError("events must be 0 or 1")
    if (predictions.time_days <= 0).any():
        raise ValueError("survival times must be positive")
    if predictions.outer_fold.nunique() < 2:
        raise ValueError("at least two outer folds are required")
    reported = pd.read_csv(result_dir / "outer_fold_metrics.csv").set_index("outer_fold")
    curves = {h: [] for h in horizons}
    rows, curve_rows = [], []
    grid = np.linspace(0, 1, 1001)
    for fold, test in predictions.groupby("outer_fold", sort=True):
        train = predictions[predictions.outer_fold != fold]
        train_survival = Surv.from_arrays(train.event.astype(bool), train.time_days / 365.25)
        test_survival = Surv.from_arrays(test.event.astype(bool), test.time_days / 365.25)
        censor = CensoringDistributionEstimator().fit(train_survival)
        time = test.time_days.to_numpy(dtype=float) / 365.25
        event = test.event.to_numpy(dtype=bool)
        risk = test.risk_scaled.to_numpy(dtype=float)
        # predict_ipcw deliberately follows the same support checks as the
        # training script's cumulative_dynamic_auc implementation.
        try:
            ipcw = censor.predict_ipcw(test_survival)
            ipcw_error = None
        except ValueError as exc:
            ipcw_error = str(exc)
        for horizon in horizons:
            row = dict(outer_fold=fold, horizon_years=horizon,
                       cases=int(((time <= horizon) & event).sum()),
                       controls=int((time > horizon).sum()))
            try:
                if ipcw_error:
                    raise ValueError(ipcw_error)
                expected = float(cumulative_dynamic_auc(
                    train_survival, test_survival, risk, [horizon]
                )[0][0])
                fpr, tpr, auc = weighted_roc(time, event, risk, ipcw, horizon)
                if not np.isfinite(expected) or not np.isclose(auc, expected, atol=1e-7):
                    raise RuntimeError(f"ROC area {auc} disagrees with survival AUC {expected}")
                key = f"AUC_{float(horizon)}yr"
                if key in reported.columns:
                    previous = float(reported.loc[fold, key])
                    if np.isfinite(previous) and not np.isclose(auc, previous, atol=1e-6):
                        raise RuntimeError(
                            f"fold {fold}, {horizon:g} y: recalculated AUC {auc:.8f} "
                            f"differs from saved AUC {previous:.8f}; check script/config"
                        )
                curves[horizon].append(np.interp(grid, fpr, tpr))
                curve_rows.extend(dict(outer_fold=fold, horizon_years=horizon,
                                       fpr=float(x), tpr=float(y)) for x, y in zip(fpr, tpr))
                row.update(auc=auc, status="ok")
            except ValueError as exc:
                row.update(auc=np.nan, status=str(exc))
                print(f"Unavailable ROC: fold {fold}, {horizon:g} years: {exc}")
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "Figure2a_ROC_fold_auc.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(output_dir / "Figure2a_ROC_fold_coordinates.csv", index=False)
    summary = table.groupby("horizon_years").auc.agg(n="count", mean="mean", sd="std").reset_index()
    summary.to_csv(output_dir / "Figure2a_ROC_mean_auc.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    for horizon in horizons:
        if not curves[horizon]:
            continue
        mean_curve = np.mean(curves[horizon], axis=0)
        stats = summary[summary.horizon_years == horizon].iloc[0]
        ax.plot(grid, mean_curve, color=COLORS.get(horizon), linewidth=2,
                label=f"{horizon:g} y: mean AUC={stats['mean']:.3f} (n={int(stats['n'])})")
    ax.plot([0, 1], [0, 1], "--", color="0.65", linewidth=1)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate",
           ylabel="True positive rate", title="TCGA-BRCA: mean outer-fold ROC")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "Figure2a_nested_time_ROC.pdf")
    plt.close(fig)


def validate_tuning_extension(reference_dir, additional_dir):
    """Require identical training protocol and patient/fold mapping."""
    configs = []
    for directory in (reference_dir, additional_dir):
        path = directory / "run_config.json"
        signature = json.loads(path.read_text()).get("signature")
        if not isinstance(signature, dict) or not signature:
            raise ValueError(f"missing run signature: {path}")
        configs.append({k: v for k, v in signature.items() if k != "freeze_layers_grid"})
    differences = [k for k in configs[0].keys() | configs[1].keys()
                   if configs[0].get(k) != configs[1].get(k)]
    if differences:
        raise ValueError("tuning runs differ beyond freeze_layers_grid: " + ", ".join(sorted(differences)))
    columns = ["sample_id", "outer_fold", "event", "time_days"]
    frames = []
    for directory in (reference_dir, additional_dir):
        frame = pd.read_csv(directory / "nested_oof_predictions.csv", usecols=columns)
        if frame.sample_id.duplicated().any() or frame.isna().any().any():
            raise ValueError(f"invalid patient mapping under {directory}")
        frames.append(frame.sort_values("sample_id").reset_index(drop=True)[columns])
    if not frames[0].equals(frames[1]):
        raise ValueError("patient IDs, survival outcomes or outer-fold assignments differ")


def plot_heatmap(result_dir, output_dir, additional_dirs=None):
    tuning = load_tuning_tables(result_dir)
    additional_dirs = additional_dirs or []
    for directory in additional_dirs:
        validate_tuning_extension(result_dir, directory)
        tuning = pd.concat([tuning, load_tuning_tables(directory)], ignore_index=True)
    keys = ["outer_fold", "batch_size", "freeze_layers"]
    if tuning.duplicated(keys).any():
        raise ValueError("multiple candidates per fold/batch/layer; this plot expects fixed mean pooling")
    batches = sorted(tuning.batch_size.unique())
    layers = sorted(tuning.freeze_layers.unique())
    folds = sorted(tuning.outer_fold.unique())
    expected = pd.MultiIndex.from_product([folds, batches, layers], names=keys)
    indexed = tuning.set_index(keys).reindex(expected)
    if indexed.mean_inner_auc.isna().any():
        raise ValueError("incomplete or non-finite batch x layer tuning grid")
    if not np.isfinite(indexed.mean_inner_auc.to_numpy(dtype=float)).all():
        raise ValueError("non-finite tuning scores")
    summary = tuning.groupby(["batch_size", "freeze_layers"]).mean_inner_auc.agg(
        mean="mean", sd="std", n_outer_training_sets="count"
    ).reset_index()
    if additional_dirs:
        # Expanded-grid selections are tuning diagnostics only. Original OOF
        # predictions were made by the original grid's selected models.
        selected = tuning.sort_values(
            ["outer_fold", "mean_inner_auc", "freeze_layers", "batch_size"],
            ascending=[True, False, True, True],
        ).drop_duplicates("outer_fold")
        selected[["outer_fold", "batch_size", "freeze_layers", "mean_inner_auc"]].to_csv(
            output_dir / "expanded_grid_inner_selections_NOT_updated_OOF.csv", index=False
        )
    else:
        selected = pd.read_csv(result_dir / "selected_hyperparameters.csv")
    if selected.outer_fold.duplicated().any() or set(selected.outer_fold) != set(folds):
        raise ValueError("selected hyperparameters must contain one row per tuning fold")
    for _, row in selected.iterrows():
        if (row.outer_fold, row.batch_size, row.freeze_layers) not in expected:
            raise ValueError("selected combination is absent from the tuning grid")
    counts = selected.groupby(["batch_size", "freeze_layers"]).size().rename("selected_count")
    summary = summary.join(counts, on=["batch_size", "freeze_layers"])
    summary["selected_count"] = summary.selected_count.fillna(0).astype(int)
    summary.to_csv(output_dir / "Figure2d_batch_layer_summary.csv", index=False)
    matrix = summary.pivot(index="freeze_layers", columns="batch_size", values="mean")
    fig, ax = plt.subplots(figsize=(7.6, 6.0))
    image = ax.imshow(matrix.to_numpy(), cmap="viridis", aspect="auto")
    ax.set_xticks(np.arange(len(batches)))
    ax.set_xticklabels([str(int(b)) for b in batches])
    ax.set_yticks(np.arange(len(layers)))
    ax.set_yticklabels([str(int(l)) for l in layers])
    for y, layer in enumerate(layers):
        for x, batch in enumerate(batches):
            row = summary[(summary.batch_size == batch) & (summary.freeze_layers == layer)].iloc[0]
            shade = image.cmap(image.norm(row['mean']))
            luminance = 0.2126 * shade[0] + 0.7152 * shade[1] + 0.0722 * shade[2]
            selection_label = "inner best" if additional_dirs else "selected"
            ax.text(x, y, f"{row['mean']:.3f}\n{selection_label} {int(row.selected_count)}/{len(folds)}",
                    ha="center", va="center", fontsize=9,
                    color="black" if luminance > 0.55 else "white")
    ax.set(xlabel="Batch size", ylabel="Frozen Transformer layers",
           title=("Expanded-grid inner-CV tuning (exploratory)" if additional_dirs
                  else "Inner-CV batch size and layer tuning"))
    fig.colorbar(image, ax=ax, label="Mean inner-CV tuning AUC")
    fig.tight_layout()
    fig.savefig(output_dir / "Figure2d_batch_layer_inner_CV_heatmap.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--horizons", type=parse_horizons, default=parse_horizons("1,3,5,10,15"))
    parser.add_argument("--panels", default="abcd", help="Any subset of abcd; default abcd")
    parser.add_argument(
        "--additional-tuning-dir", action="append", default=[],
        help="Add a matching run with extra layer values to an exploratory heatmap; requires --panels d",
    )
    args = parser.parse_args()
    if not args.panels or set(args.panels) - set("abcd"):
        parser.error("--panels must be a subset of abcd")
    if args.additional_tuning_dir and args.panels != "d":
        parser.error("--additional-tuning-dir requires --panels d; expanded tuning does not update OOF results")
    result_dir, output_dir = Path(args.result_dir).resolve(), Path(args.out_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if "a" in args.panels:
        plot_roc(result_dir, output_dir, args.horizons)
    if "b" in args.panels:
        from plot_nested_oof_km import main as plot_km

        plot_km(["--result-dir", str(result_dir), "--out",
                 str(output_dir / "Figure2b_nested_KM_15yr.pdf"),
                 "--title", "TCGA-BRCA: nested-CV held-out predictions",
                 "--max-years", "15", "--display-years", "1,3,5,10,15"])
    if "c" in args.panels:
        plot_outer_performance(result_dir, output_dir / "Figure2c_outer_fold_performance.pdf", args.horizons)
    if "d" in args.panels:
        plot_heatmap(result_dir, output_dir,
                     [Path(p).resolve() for p in args.additional_tuning_dir])
    (output_dir / "python_figures_methods.json").write_text(json.dumps({
        "panels": args.panels,
        "roc": "Mean interpolated fold ROC; legends give exact mean fold AUC, not pooled AUC",
        "roc_censoring": "IPCW from complementary outer-training survival records",
        "roc_auc_check": "Checks computed areas against sksurv and saved outer-fold AUCs",
        "tuning": "Inner-CV tuning scores only; counts indicate fold-specific selections",
        "performance_error_bars": "SD across outer folds, not a confidence interval",
        "models_refitted": False,
        "additional_tuning_directories": args.additional_tuning_dir,
        "expanded_grid_oof_updated": False,
    }, indent=2) + "\n")
    print(f"Saved panels {args.panels.upper()} to {output_dir}")


if __name__ == "__main__":
    main()
