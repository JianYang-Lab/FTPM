#!/usr/bin/env python3
"""Cross-fitted multimodal Cox analysis for FTPM, TMB, and clinical data.

For every outer fold, the Cox model is fitted on that fold's training patients
using inner-OOF FTPM scores and is applied once to the outer test patients.
Risk cut-points and linear-predictor scaling are derived from the training
patients only.  The script produces the seven model combinations described in
the manuscript together with fold-level C-index, time-dependent AUC, pooled
held-out KM/log-rank results, and plotting tables for Figure 5.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from sksurv.metrics import cumulative_dynamic_auc
from sksurv.util import Surv


DEFAULT_CANCERS = [
    "BRCA",
    "KIRC",
    "LUSC",
    "OV",
    "LUAD",
    "GBM",
    "LAML",
    "LGG",
    "STAD",
    "LIHC",
    "SKCM",
    "BLCA",
]

MODEL_SPECS = {
    "FTPM_TMB_clinic": ["FTPM", "TMB", "age_group", "gender"],
    "FTPM_clinic": ["FTPM", "age_group", "gender"],
    "TMB_clinic": ["TMB", "age_group", "gender"],
    "FTPM_TMB": ["FTPM", "TMB"],
    "FTPM": ["FTPM"],
    "TMB": ["TMB"],
    "clinic": ["age_group", "gender"],
}


def comma_separated(value: str) -> list[str]:
    result = [item.strip() for item in value.split(",") if item.strip()]
    if not result:
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated list")
    return result


def comma_separated_floats(value: str) -> list[float]:
    result = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not result or any(item <= 0 for item in result):
        raise argparse.ArgumentTypeError("expected positive comma-separated numbers")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Leakage-safe cross-fitted seven-model multimodal Cox analysis."
    )
    parser.add_argument(
        "--nested-template",
        required=True,
        help=(
            "Nested-CV result directory template containing {cancer}; each "
            "directory must contain outer_fold_*/selected_inner_oof_predictions.csv "
            "and outer_test_predictions.csv."
        ),
    )
    parser.add_argument(
        "--meta-template",
        required=True,
        help="Clinical/TMB CSV template containing {cancer} (e.g. TCGA-{cancer}.tmb.csv).",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--cancers", type=comma_separated, default=DEFAULT_CANCERS
    )
    parser.add_argument("--sample-id-column", default="Tumor_Sample_Barcode")
    parser.add_argument("--time-column", default="time")
    parser.add_argument("--event-column", default="event")
    parser.add_argument(
        "--time-unit", choices=("days", "months", "years"), default="months"
    )
    parser.add_argument(
        "--categorical-columns",
        type=comma_separated,
        default=["age_group", "gender"],
    )
    parser.add_argument(
        "--horizons",
        type=comma_separated_floats,
        default=comma_separated_floats("1,3,5,10,15"),
        help=(
            "Held-out evaluation horizons in years. Interpret longer-horizon "
            "results with cohort-specific case/control support."
        ),
    )
    parser.add_argument("--penalizer", type=float, default=0.0)
    return parser


def to_years(values: pd.Series, unit: str) -> np.ndarray:
    result = values.to_numpy(dtype=float)
    if unit == "days":
        return result / 365.25
    if unit == "months":
        return result / 12.0
    return result


def robust_reference(values: np.ndarray) -> tuple[float, float]:
    median = float(np.median(values))
    q25, q75 = np.quantile(values, [0.25, 0.75])
    scale = float(q75 - q25)
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = float(np.std(values, ddof=1)) if len(values) > 1 else 1.0
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = 1.0
    return median, scale


def bh_fdr(p_values: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(p_values), dtype=float)
    result = np.full(len(values), np.nan)
    finite_positions = np.where(np.isfinite(values))[0]
    if not len(finite_positions):
        return result
    finite_values = values[finite_positions]
    order = np.argsort(finite_values)
    ranked = finite_values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    result[finite_positions] = adjusted[inverse]
    return result


def load_fold_predictions(result_dir: Path, fold_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_path = fold_dir / "selected_inner_oof_predictions.csv"
    test_path = fold_dir / "outer_test_predictions.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"missing nested-CV fold artifacts under {fold_dir}; rerun FTPM_nested_cv.py"
        )
    train = pd.read_csv(train_path, dtype={"sample_id": str})
    test = pd.read_csv(test_path, dtype={"sample_id": str})
    fold = int(fold_dir.name.rsplit("_", 1)[1])
    reference = pd.read_csv(result_dir / "nested_oof_predictions.csv", dtype={"sample_id": str})
    if reference.sample_id.duplicated().any() or reference.sample_id.isna().any():
        raise ValueError("invalid outer OOF patient IDs")
    required = {"sample_id", "risk_scaled", "outer_fold", "event", "batch_size", "freeze_layers"}
    for name, table in (("train", train), ("test", test)):
        missing = required - set(table.columns)
        if missing:
            raise ValueError(f"{name} predictions missing columns: {sorted(missing)}")
        if table["sample_id"].astype(str).duplicated().any():
            raise ValueError(f"duplicate sample IDs in {name} predictions: {fold_dir}")
        if not table.outer_fold.eq(fold).all() or not np.isfinite(table.risk_scaled).all():
            raise ValueError(f"invalid fold or risk values in {fold_dir}")
        mask = reference.outer_fold.eq(fold)
        expected = reference.loc[mask if name == "test" else ~mask, "sample_id"]
        if set(table.sample_id.astype(str)) != set(expected):
            raise ValueError(f"unexpected {name} patient set in {fold_dir}")
    if "inner_fold" not in train or train.inner_fold.isna().any() or train.inner_fold.nunique() < 2:
        raise ValueError(f"missing inner-OOF assignments in {fold_dir}")
    for key in ("batch_size", "freeze_layers"):
        if set(train[key]) != set(test[key]) or test[key].nunique() != 1:
            raise ValueError(f"inconsistent {key} in {fold_dir}")
    expected_test = reference.loc[mask].set_index("sample_id")
    if not np.allclose(test.risk_scaled, expected_test.loc[test.sample_id.astype(str), "risk_scaled"]):
        raise ValueError(f"test scores differ from the outer OOF file in {fold_dir}")
    overlap = set(train["sample_id"].astype(str)) & set(test["sample_id"].astype(str))
    if overlap:
        raise ValueError(f"train/test overlap in {fold_dir}: {sorted(overlap)[:5]}")
    return train, test


def merge_metadata(
    predictions: pd.DataFrame,
    metadata: pd.DataFrame,
    sample_id_column: str,
    event_column: str = "event",
) -> pd.DataFrame:
    pred = predictions[["sample_id", "risk_scaled", "event"]].rename(
        columns={"event": "__ftpm_event"}
    )
    pred["sample_id"] = pred["sample_id"].astype(str)
    meta = metadata.copy()
    meta[sample_id_column] = meta[sample_id_column].astype(str)
    if meta[sample_id_column].duplicated().any():
        raise ValueError(f"metadata sample IDs are not unique: {sample_id_column}")
    merged = pred.merge(
        meta,
        left_on="sample_id",
        right_on=sample_id_column,
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(pred):
        missing = sorted(set(pred["sample_id"]) - set(merged["sample_id"]))
        raise ValueError(f"metadata missing {len(missing)} prediction samples: {missing[:5]}")
    if not merged["__ftpm_event"].eq(pd.to_numeric(merged[event_column])).all():
        raise ValueError("event status disagrees between FTPM and clinical data")
    merged["FTPM"] = merged["risk_scaled"].astype(float)
    return merged


def usable_terms(train: pd.DataFrame, requested: Sequence[str]) -> list[str]:
    terms: list[str] = []
    for term in requested:
        if term not in train.columns:
            continue
        nonmissing = train[term].dropna()
        if len(nonmissing) and nonmissing.nunique() > 1:
            terms.append(term)
    if not terms:
        raise ValueError(f"no usable covariates among {list(requested)}")
    return terms


def design_matrices(
    train: pd.DataFrame,
    test: pd.DataFrame,
    requested_terms: Sequence[str],
    categorical_columns: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    terms = usable_terms(train, requested_terms)
    categorical = [term for term in terms if term in categorical_columns]
    train_x = train[terms].copy()
    test_x = test[terms].copy()
    for column in terms:
        if column not in categorical:
            train_x[column] = pd.to_numeric(train_x[column], errors="coerce")
            test_x[column] = pd.to_numeric(test_x[column], errors="coerce")
    if categorical:
        # Fix the reference category and design columns on training data.
        # Missing and unseen levels are excluded by the complete-case mask.
        for column in categorical:
            dtype = pd.CategoricalDtype(categories=sorted(train_x[column].dropna().unique()))
            train_x[column] = train_x[column].astype(dtype)
            test_x[column] = test_x[column].astype(dtype)
        train_missing = train_x[categorical].isna().any(axis=1)
        test_missing = test_x[categorical].isna().any(axis=1)
        train_x = pd.get_dummies(train_x, columns=categorical, drop_first=True, dtype=float)
        test_x = pd.get_dummies(test_x, columns=categorical, drop_first=True, dtype=float)
        train_x.loc[train_missing, :] = np.nan
        test_x.loc[test_missing, :] = np.nan
    test_x = test_x.reindex(columns=train_x.columns, fill_value=0.0)
    train_x = train_x.astype(float)
    test_x = test_x.astype(float)
    variable_columns = [
        column
        for column in train_x.columns
        if train_x[column].notna().any() and train_x[column].nunique(dropna=True) > 1
    ]
    if not variable_columns:
        raise ValueError(f"model has no variable design columns for {requested_terms}")
    return train_x[variable_columns], test_x[variable_columns], variable_columns


def complete_case_positions(
    frame: pd.DataFrame,
    matrix: pd.DataFrame,
    time_column: str,
    event_column: str,
) -> np.ndarray:
    valid = matrix.notna().all(axis=1)
    valid &= pd.to_numeric(frame[time_column], errors="coerce").notna()
    valid &= pd.to_numeric(frame[event_column], errors="coerce").isin([0, 1])
    valid &= pd.to_numeric(frame[time_column], errors="coerce") > 0
    return np.where(valid.to_numpy())[0]


def fold_auc(
    train_time: np.ndarray,
    train_event: np.ndarray,
    test_time: np.ndarray,
    test_event: np.ndarray,
    test_risk: np.ndarray,
    horizons: Sequence[float],
) -> dict[str, float]:
    train_survival = Surv.from_arrays(train_event.astype(bool), train_time)
    test_survival = Surv.from_arrays(test_event.astype(bool), test_time)
    result: dict[str, float] = {}
    for horizon in horizons:
        key = f"AUC_{horizon:g}yr"
        try:
            auc, _ = cumulative_dynamic_auc(
                train_survival, test_survival, test_risk, times=[horizon]
            )
            result[key] = float(auc[0])
        except Exception:
            result[key] = float("nan")
    return result


def crossfit_one_model(
    train: pd.DataFrame,
    test: pd.DataFrame,
    requested_terms: Sequence[str],
    categorical_columns: Sequence[str],
    time_column: str,
    event_column: str,
    time_unit: str,
    horizons: Sequence[float],
    penalizer: float,
) -> tuple[dict[str, float], pd.DataFrame]:
    train_x, test_x, design_columns = design_matrices(
        train, test, requested_terms, categorical_columns
    )
    train_positions = complete_case_positions(train, train_x, time_column, event_column)
    test_positions = complete_case_positions(test, test_x, time_column, event_column)
    if len(train_positions) < 10 or len(test_positions) < 2:
        raise ValueError(
            f"insufficient complete cases: train={len(train_positions)}, test={len(test_positions)}"
        )
    train_cc = train.iloc[train_positions].copy()
    test_cc = test.iloc[test_positions].copy()
    train_x = train_x.iloc[train_positions].copy()
    test_x = test_x.iloc[test_positions].copy()
    train_time = to_years(train_cc[time_column], time_unit)
    test_time = to_years(test_cc[time_column], time_unit)
    train_event = train_cc[event_column].to_numpy(dtype=int)
    test_event = test_cc[event_column].to_numpy(dtype=int)

    fit_table = train_x.copy()
    fit_table["__time_years"] = train_time
    fit_table["__event"] = train_event
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(fit_table, duration_col="__time_years", event_col="__event")
    train_lp = cph.predict_log_partial_hazard(train_x).to_numpy(dtype=float).reshape(-1)
    test_lp = cph.predict_log_partial_hazard(test_x).to_numpy(dtype=float).reshape(-1)
    median, iqr = robust_reference(train_lp)
    test_lp_scaled = (test_lp - median) / iqr
    cindex = float(concordance_index(test_time, -test_lp_scaled, test_event))
    aucs = fold_auc(
        train_time,
        train_event,
        test_time,
        test_event,
        test_lp_scaled,
        horizons,
    )
    metrics: dict[str, float] = {
        "c_index": cindex,
        "n_train": float(len(train_cc)),
        "n_test": float(len(test_cc)),
        "training_lp_median": median,
        "training_lp_iqr": iqr,
    }
    metrics.update(aucs)
    predictions = pd.DataFrame(
        {
            "sample_id": test_cc["sample_id"].astype(str).to_numpy(),
            "time_years": test_time,
            "event": test_event,
            "linear_predictor": test_lp,
            "linear_predictor_scaled": test_lp_scaled,
            "risk_group": np.where(test_lp_scaled > 0, "High risk", "Low risk"),
        }
    )
    predictions.attrs["design_columns"] = design_columns
    return metrics, predictions


def pooled_logrank(predictions: pd.DataFrame) -> float:
    high = predictions[predictions["risk_group"] == "High risk"]
    low = predictions[predictions["risk_group"] == "Low risk"]
    if high.empty or low.empty:
        return float("nan")
    return float(
        logrank_test(
            high["time_years"],
            low["time_years"],
            high["event"],
            low["event"],
        ).p_value
    )


def plot_km(predictions: pd.DataFrame, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    colors = {"High risk": "#E7B800", "Low risk": "#2E9FDF"}
    kmf = KaplanMeierFitter()
    for group in ("High risk", "Low risk"):
        subset = predictions[predictions["risk_group"] == group]
        if subset.empty:
            continue
        kmf.fit(subset["time_years"], subset["event"], label=group)
        kmf.plot_survival_function(
            ax=ax, ci_show=False, color=colors[group], censor_styles={"ms": 3}
        )
    p_value = pooled_logrank(predictions)
    ax.text(0.04, 0.05, f"log-rank p = {p_value:.3g}", transform=ax.transAxes)
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Survival probability")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_metric_boxplot(
    metrics: pd.DataFrame,
    metric: str,
    ylabel: str,
    output_path: Path,
) -> None:
    model_order = list(MODEL_SPECS)
    cancer_order = list(metrics["cancer"].unique())
    if not cancer_order:
        return
    fig, ax = plt.subplots(figsize=(max(10, len(cancer_order) * 0.85), 5.2))
    width = 0.1
    colors = plt.cm.tab10(np.linspace(0, 1, len(model_order)))
    for model_index, (model, color) in enumerate(zip(model_order, colors)):
        positions = []
        values = []
        for cancer_index, cancer in enumerate(cancer_order):
            subset = metrics[(metrics["cancer"] == cancer) & (metrics["model"] == model)]
            finite = subset[metric].dropna().to_numpy(dtype=float)
            if not len(finite):
                continue
            positions.append(cancer_index + (model_index - 3) * width)
            values.append(finite)
        if values:
            boxes = ax.boxplot(
                values,
                positions=positions,
                widths=width * 0.85,
                patch_artist=True,
                manage_ticks=False,
                showfliers=False,
            )
            for box in boxes["boxes"]:
                box.set_facecolor(color)
                box.set_alpha(0.75)
            ax.plot([], [], color=color, lw=7, label=model)
    ax.set_xticks(range(len(cancer_order)))
    ax.set_xticklabels(cancer_order, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Cancer type")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_single_cancer_comparison(
    metrics: pd.DataFrame,
    cancer: str,
    auc_columns: Sequence[str],
    output_path: Path,
) -> None:
    subset = metrics[metrics["cancer"] == cancer].copy()
    if subset.empty:
        return
    subset["mean_survival_auc"] = subset[list(auc_columns)].mean(axis=1, skipna=True)
    model_order = [model for model in MODEL_SPECS if model in set(subset["model"])]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, metric, ylabel in (
        (axes[0], "c_index", "Outer-fold C-index"),
        (axes[1], "mean_survival_auc", "Mean outer-fold survival AUC"),
    ):
        values = [
            subset[subset["model"] == model][metric].dropna().to_numpy(dtype=float)
            for model in model_order
        ]
        ax.boxplot(values, labels=model_order, showfliers=True)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=55)
        ax.set_title(cancer)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def summarize_fold_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        column for column in metrics.columns if column == "c_index" or column.startswith("AUC_")
    ]
    rows: list[dict[str, object]] = []
    for (cancer, model), subset in metrics.groupby(["cancer", "model"], sort=False):
        row: dict[str, object] = {"cancer": cancer, "model": model}
        for column in metric_columns:
            values = subset[column].dropna().to_numpy(dtype=float)
            row[f"{column}_mean"] = float(np.mean(values)) if len(values) else np.nan
            row[f"{column}_sd"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
            )
            row[f"{column}_se"] = (
                float(np.std(values, ddof=1) / np.sqrt(len(values)))
                if len(values) > 1
                else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    output_root = Path(args.out).resolve()
    if len(set(args.cancers)) != len(args.cancers):
        raise ValueError("duplicate cancer codes")
    if len(args.cancers) > 1 and any(
        "{cancer}" not in template for template in (args.nested_template, args.meta_template)
    ):
        raise ValueError("multi-cohort paths must include {cancer}")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"choose an empty multimodal output directory: {output_root}")
    table_dir = output_root / "tables"
    figure_dir = output_root / "figures"
    prediction_dir = output_root / "predictions"
    for directory in (table_dir, figure_dir, prediction_dir):
        directory.mkdir(parents=True, exist_ok=True)

    fold_metrics: list[dict[str, object]] = []
    pooled_prediction_tables: list[pd.DataFrame] = []
    logrank_rows: list[dict[str, object]] = []

    for cancer in args.cancers:
        print(f"=== {cancer} ===", flush=True)
        result_dir = Path(args.nested_template.format(cancer=cancer)).resolve()
        meta_path = Path(args.meta_template.format(cancer=cancer)).resolve()
        metadata = pd.read_csv(meta_path, dtype={args.sample_id_column: str})
        required_meta = {
            args.sample_id_column,
            args.time_column,
            args.event_column,
            "TMB",
            "age_group",
        }
        missing_meta = required_meta - set(metadata.columns)
        if missing_meta:
            raise ValueError(f"{meta_path} missing columns: {sorted(missing_meta)}")
        fold_dirs = sorted(path for path in result_dir.glob("outer_fold_*") if path.is_dir())
        if not fold_dirs:
            raise FileNotFoundError(f"no outer_fold_* directories under {result_dir}")
        signature = json.loads((result_dir / "run_config.json").read_text())["signature"]
        if {p.name for p in fold_dirs} != {f"outer_fold_{i}" for i in range(signature["outer_splits"])}:
            raise ValueError(f"incomplete outer folds under {result_dir}")
        cancer_predictions: dict[str, list[pd.DataFrame]] = {
            model: [] for model in MODEL_SPECS
        }

        for fold_dir in fold_dirs:
            fold_id = int(fold_dir.name.rsplit("_", 1)[1])
            train_predictions, test_predictions = load_fold_predictions(
                result_dir, fold_dir
            )
            train = merge_metadata(
                train_predictions, metadata, args.sample_id_column, args.event_column
            )
            test = merge_metadata(test_predictions, metadata, args.sample_id_column, args.event_column)
            for model, requested_terms in MODEL_SPECS.items():
                try:
                    metrics, predictions = crossfit_one_model(
                        train,
                        test,
                        requested_terms,
                        args.categorical_columns,
                        args.time_column,
                        args.event_column,
                        args.time_unit,
                        args.horizons,
                        args.penalizer,
                    )
                except Exception as exc:
                    fold_metrics.append(
                        {
                            "cancer": cancer,
                            "outer_fold": fold_id,
                            "model": model,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    continue
                metric_row: dict[str, object] = {
                    "cancer": cancer,
                    "outer_fold": fold_id,
                    "model": model,
                    "error": "",
                }
                metric_row.update(metrics)
                fold_metrics.append(metric_row)
                predictions["cancer"] = cancer
                predictions["outer_fold"] = fold_id
                predictions["model"] = model
                cancer_predictions[model].append(predictions)

        for model, tables in cancer_predictions.items():
            if len(tables) != len(fold_dirs):
                continue
            pooled = pd.concat(tables, ignore_index=True)
            pooled_prediction_tables.append(pooled)
            pooled.to_csv(
                prediction_dir / f"{cancer}_{model}_heldout_predictions.csv",
                index=False,
            )
            p_value = pooled_logrank(pooled)
            logrank_rows.append(
                {
                    "cancer": cancer,
                    "model": model,
                    "n": len(pooled),
                    "n_high": int((pooled["risk_group"] == "High risk").sum()),
                    "n_low": int((pooled["risk_group"] == "Low risk").sum()),
                    "logrank_p": p_value,
                }
            )
            if model == "FTPM_TMB_clinic":
                plot_km(
                    pooled,
                    f"Cross-fitted FTPM + TMB + clinic: {cancer}",
                    figure_dir / f"Figure5c_KM_{cancer}.pdf",
                )

    metrics_table = pd.DataFrame(fold_metrics)
    metrics_table.to_csv(table_dir / "Table_S10_outer_fold_metrics.csv", index=False)
    if metrics_table.empty:
        raise RuntimeError("no multimodal models were evaluated")
    successful_metrics = metrics_table[metrics_table["error"].fillna("") == ""].copy()
    expected_counts = metrics_table.groupby(["cancer", "model"]).size()
    successful_counts = successful_metrics.groupby(["cancer", "model"]).size()
    complete = successful_counts[successful_counts == expected_counts.reindex(successful_counts.index)]
    successful_metrics = successful_metrics.set_index(["cancer", "model"])
    successful_metrics = successful_metrics[successful_metrics.index.isin(complete.index)].reset_index()
    if successful_metrics.empty:
        raise RuntimeError(
            "no model completed every fold; inspect Table_S10_outer_fold_metrics.csv"
        )
    summary = summarize_fold_metrics(successful_metrics)
    summary.to_csv(table_dir / "Table_S7_S8_crossfit_summary.csv", index=False)
    logrank_table = pd.DataFrame(logrank_rows)
    if not logrank_table.empty:
        logrank_table["logrank_fdr_within_model"] = np.nan
        for model, positions in logrank_table.groupby("model").groups.items():
            logrank_table.loc[positions, "logrank_fdr_within_model"] = bh_fdr(
                logrank_table.loc[positions, "logrank_p"]
            )
    logrank_table.to_csv(table_dir / "Table_S9_crossfit_logrank.csv", index=False)
    if pooled_prediction_tables:
        pd.concat(pooled_prediction_tables, ignore_index=True).to_csv(
            prediction_dir / "all_heldout_predictions.csv", index=False
        )

    plot_metric_boxplot(
        successful_metrics,
        "c_index",
        "Outer-fold C-index",
        figure_dir / "Figure5a_crossfit_Cindex.pdf",
    )
    auc_columns = [
        column for column in successful_metrics.columns if column.startswith("AUC_")
    ]
    if auc_columns:
        auc_long = successful_metrics.melt(
            id_vars=["cancer", "outer_fold", "model"],
            value_vars=auc_columns,
            var_name="horizon",
            value_name="mean_survival_auc",
        )
        auc_by_fold = (
            auc_long.groupby(["cancer", "outer_fold", "model"], as_index=False)[
                "mean_survival_auc"
            ]
            .mean()
        )
        plot_metric_boxplot(
            auc_by_fold,
            "mean_survival_auc",
            "Mean outer-fold survival AUC",
            figure_dir / "Figure5b_crossfit_AUC.pdf",
        )
        plot_single_cancer_comparison(
            successful_metrics,
            "BRCA",
            auc_columns,
            figure_dir / "Figure5d_crossfit_BRCA.pdf",
        )
        plot_single_cancer_comparison(
            successful_metrics,
            "SKCM",
            auc_columns,
            figure_dir / "Figure5e_crossfit_SKCM.pdf",
        )

    provenance = {
        "analysis": "cross_fitted_multimodal_cox",
        "cox_training_feature": "selected candidate's inner-OOF FTPM predictions",
        "cox_test_feature": "outer-fold held-out FTPM predictions",
        "cox_coefficients": "fitted separately within each outer-training fold",
        "risk_cutpoint": "median Cox linear predictor in each outer-training fold",
        "reported_metrics": "outer-fold held-out only",
        "models": MODEL_SPECS,
        "time_unit": args.time_unit,
        "horizons_years": args.horizons,
        "penalizer": args.penalizer,
    }
    (output_root / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
