from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from forest_CI_p_FTPM_TMB_clinic import (
    CANCERS,
    CONFIGS,
    RESULT_COLUMNS,
    CancerCfg,
    concordance_noether,
    fit_cox_and_summary,
    forest_plot,
    km_plot,
    load_cancer_data,
)


ANALYSIS_CONFIGS: List[CancerCfg] = list(CONFIGS)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Python conversion of the R forest/KM/C-index analysis."
        )
    )
    parser.add_argument(
        "--score-template",
        required=True,
        help=(
            "Risk-score path containing {cancer}; optional {fold} is replaced "
            "with the R-selected fold. Column 1 is used for FTPM grouping."
        ),
    )
    parser.add_argument(
        "--sid-template",
        required=True,
        help="Sample-ID path containing {cancer} and optional {fold}.",
    )
    parser.add_argument(
        "--meta-template",
        required=True,
        help=(
            "Clinical/TMB CSV path. {cancer} is replaced with TCGA-<type>."
        ),
    )
    parser.add_argument("--fig-dir", required=True)
    parser.add_argument("--km-dir", required=True)
    parser.add_argument("--tbl-dir", required=True)
    return parser


def store_model_statistics(
    result: pd.DataFrame,
    cancer: str,
    linear_predictor: np.ndarray,
    c_index_value: float,
    c_index_se: float,
    model_test_p: float,
    model_data: pd.DataFrame,
) -> None:
    """Populate the same eight columns as each R result matrix."""
    result.loc[cancer, "c_index1"] = c_index_value
    result.loc[cancer, "c_index1_se"] = c_index_se
    result.loc[cancer, "p_logrank1"] = model_test_p

    c2, se2, lower2, upper2, p2 = concordance_noether(
        linear_predictor,
        model_data["time"].to_numpy(dtype=float),
        model_data["event"].to_numpy(dtype=float),
    )
    result.loc[cancer, "c_index2"] = c2
    result.loc[cancer, "c_index2_se"] = se2
    result.loc[cancer, "c_index2_lower"] = lower2
    result.loc[cancer, "c_index2_upper"] = upper2
    result.loc[cancer, "p_logrank2"] = p2


def fit_plot_store(
    meta: pd.DataFrame,
    terms: List[str],
    title: str,
    output_path: str,
    result: pd.DataFrame,
    cancer: str,
):
    """Fit one R-equivalent Cox formula, plot it, and store its metrics."""
    cph, summary, linear_predictor, c_value, c_se, test_p, model_data = (
        fit_cox_and_summary(meta, terms)
    )
    forest_plot(summary, title, output_path)
    store_model_statistics(
        result,
        cancer,
        linear_predictor,
        c_value,
        c_se,
        test_p,
        model_data,
    )
    return cph, linear_predictor, model_data


def run_one_cancer(
    config: CancerCfg,
    args: argparse.Namespace,
    result_base_tmb_ftpm: pd.DataFrame,
    result_tmb_ftpm: pd.DataFrame,
    result_ftpm: pd.DataFrame,
    result_ftpm_clinic: pd.DataFrame,
) -> None:
    print(f"=== processing {config.name} ===", flush=True)
    meta, cancer_full = load_cancer_data(config, args)

    # 1.1: age_group + gender + TMB + FTPM.
    if config.baseline == "no_gender":
        full_terms = ["age_group", "TMB", "FTPM"]
    else:
        full_terms = ["age_group", "gender", "TMB", "FTPM"]

    _, full_lp, full_data = fit_plot_store(
        meta,
        full_terms,
        (
            "Hazard ratio of baseline_TMB_FTPM Cox proportional "
            f"model in {cancer_full}"
        ),
        os.path.join(
            args.fig_dir,
            f"fig2.forest_baseline_TMB_FTPM_{cancer_full}.pdf",
        ),
        result_base_tmb_ftpm,
        config.name,
    )

    km_data = meta.loc[
        full_data.index,
        ["Tumor_Sample_Barcode", "event", "time"],
    ].copy()
    km_data.columns = ["sample_ids", "OS.event", "OS.time"]
    km_data["pre"] = full_lp
    median_lp = float(np.quantile(full_lp, 0.50))
    km_data["pre_group"] = np.where(
        km_data["pre"] > median_lp,
        "High risk group",
        "Low risk group",
    )
    km_plot(
        km_data,
        "pre_group",
        "OS.time",
        "OS.event",
        f"KM curve of base_TMB_FTPM\non {cancer_full}",
        os.path.join(
            args.km_dir,
            f"fig1.KM_baseline_TMB_FTPM_{cancer_full}.pdf",
        ),
    )

    # 1.2: TMB + FTPM.
    fit_plot_store(
        meta,
        ["TMB", "FTPM"],
        (
            "Hazard ratio of TMB_FTPM Cox proportional "
            f"model in {cancer_full}"
        ),
        os.path.join(
            args.fig_dir,
            f"fig2.forest_TMB_FTPM_{cancer_full}.pdf",
        ),
        result_tmb_ftpm,
        config.name,
    )

    # 1.3: FTPM.
    fit_plot_store(
        meta,
        ["FTPM"],
        f"Hazard ratio of FTPM Cox proportional model in {cancer_full}",
        os.path.join(
            args.fig_dir,
            f"fig2.forest_FTPM_{cancer_full}.pdf",
        ),
        result_ftpm,
        config.name,
    )

    if config.baseline == "no_gender":
        clinic_terms = ["age_group", "FTPM"]
    else:
        clinic_terms = ["age_group", "gender", "FTPM"]


    if config.name == "BRCA":
        clinic_filename = f"fig2.forest_FTPM_clinic{cancer_full}.pdf"
    else:
        clinic_filename = f"fig2.forest_FTPM_clinic_{cancer_full}.pdf"

    fit_plot_store(
        meta,
        clinic_terms,
        (
            "Hazard ratio of FTPM_clinic Cox proportional "
            f"model in {cancer_full}"
        ),
        os.path.join(args.fig_dir, clinic_filename),
        result_ftpm_clinic,
        config.name,
    )


def main(argv=None) -> None:
    warnings.warn(
        "This historical script fits and evaluates Cox models on the same "
        "patients. Do not use its C-index, AUC, or KM output as predictive "
        "performance. Use crossfit_multimodal_survival.py for revised results.",
        RuntimeWarning,
        stacklevel=2,
    )
    args = build_arg_parser().parse_args(argv)
    for directory in (args.fig_dir, args.km_dir, args.tbl_dir):
        Path(directory).mkdir(parents=True, exist_ok=True)

    result_base_tmb_ftpm = pd.DataFrame(
        0.0, index=CANCERS, columns=RESULT_COLUMNS)
    result_tmb_ftpm = pd.DataFrame(
        0.0, index=CANCERS, columns=RESULT_COLUMNS)
    result_ftpm = pd.DataFrame(
        0.0, index=CANCERS, columns=RESULT_COLUMNS)
    result_ftpm_clinic = pd.DataFrame(
        0.0, index=CANCERS, columns=RESULT_COLUMNS)

    for config in ANALYSIS_CONFIGS:
        run_one_cancer(
            config,
            args,
            result_base_tmb_ftpm,
            result_tmb_ftpm,
            result_ftpm,
            result_ftpm_clinic,
        )

    result_ftpm.to_csv(
        os.path.join(args.tbl_dir, "table1.CI_p_FTPM.csv"))
    result_tmb_ftpm.to_csv(
        os.path.join(args.tbl_dir, "table1.CI_p_TMB_FTPM.csv"))
    result_base_tmb_ftpm.to_csv(
        os.path.join(
            args.tbl_dir,
            "table1.CI_p_baseline_TMB_FTPM.csv",
        )
    )



if __name__ == "__main__":
    main()
