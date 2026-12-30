from __future__ import annotations

import argparse
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from scipy import stats


CANCERS = ["BRCA", "KIRC", "LUSC", "LUAD", "OV", "GBM", "LAML", "PRAD",
           "THCA", "HNSC", "COAD", "LGG", "STAD", "LIHC", "SKCM", "BLCA"]

RESULT_COLUMNS = ["c_index1", "c_index1_se", "p_logrank1",
                  "c_index2", "c_index2_se", "c_index2_lower",
                  "c_index2_upper", "p_logrank2"]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Forest / KM / C-index analysis on geneformer OOF risk scores.")
    p.add_argument("--score-template", required=True,
                   help="Path template for OOF risk-score files. Must contain "
                        "{cancer}; may also contain {fold}. Example: "
                        "risk/TCGA-{cancer}/T2.fold_{fold}_..._y_socre.txt")
    p.add_argument("--sid-template", required=True,
                   help="Path template for sample-id files. Supports {cancer} "
                        "and optional {fold}.")
    p.add_argument("--meta-template", required=True,
                   help="Path template for clinical/TMB CSV. Supports {cancer} "
                        "(value is full cancer name including 'TCGA-' prefix). "
                        "Example: tmb/{cancer}.tmb.csv")
    p.add_argument("--fig-dir", required=True,
                   help="Output directory for forest-plot PDFs.")
    p.add_argument("--km-dir", required=True,
                   help="Output directory for KM-curve PDFs.")
    p.add_argument("--tbl-dir", required=True,
                   help="Output directory for summary CSV tables.")
    return p


@dataclass
class CancerCfg:
    name: str      # e.g. "LGG"
    i: int         # 1-based index into CANCERS (matches R)
    baseline: str  # "full" (age+gender+TMB+pre_FTPM) or "no_gender" (age+TMB+pre_FTPM)
    fold: int
    quantile: float
    initial_group: str
    comparison: str
    replacement_group: str


CONFIGS: List[CancerCfg] = [
    CancerCfg("LGG",  12, "full",      0, .50, "Low risk group",  "gt", "High risk group"),
    CancerCfg("LAML",  7, "full",      2, .40, "High risk group", "gt", "Low risk group"),
    CancerCfg("KIRC",  2, "full",      3, .50, "Low risk group",  "lt", "High risk group"),
    CancerCfg("BLCA", 16, "full",      1, .50, "Low risk group",  "gt", "High risk group"),
    CancerCfg("LIHC", 14, "full",      3, .40, "High risk group", "gt", "Low risk group"),
    CancerCfg("STAD", 13, "full",      0, .40, "Low risk group",  "gt", "High risk group"),
    CancerCfg("GBM",   6, "full",      2, .50, "High risk group", "lt", "Low risk group"),
    CancerCfg("LUSC",  3, "full",      4, .30, "Low risk group",  "lt", "High risk group"),
    CancerCfg("OV",    5, "no_gender", 1, .40, "Low risk group",  "lt", "High risk group"),
    CancerCfg("LUAD",  4, "full",      1, .50, "High risk group", "gt", "Low risk group"),
    CancerCfg("SKCM", 15, "full",      3, .50, "High risk group", "lt", "Low risk group"),
    CancerCfg("BRCA",  1, "no_gender", 4, .50, "High risk group", "gt", "Low risk group"),
    CancerCfg("PRAD",  8, "full",      0, .50, "Low risk group",  "gt", "High risk group"),
    CancerCfg("THCA",  9, "full",      0, .50, "Low risk group",  "gt", "High risk group"),
    CancerCfg("HNSC", 10, "full",      0, .50, "Low risk group",  "gt", "High risk group"),
    CancerCfg("COAD", 11, "full",      0, .50, "Low risk group",  "gt", "High risk group"),
]


# ---------- helpers ----------

def concordance_noether(risk_score: np.ndarray, time: np.ndarray, event: np.ndarray):

    mask = ~(np.isnan(risk_score) | np.isnan(time) | np.isnan(event))
    rs, t, e = risk_score[mask], time[mask], event[mask].astype(int)

    c = concordance_index(t, -rs, e)

    # Noether SE for U-statistic. Compute over comparable pairs.
    n = len(rs)
    concordant_per_i = np.zeros(n)
    comparable_per_i = np.zeros(n)
    for i in range(n):
        # pair i with all j where one is the "case" (event=1, shorter time)
        # comparable if min(t_i, t_j) corresponds to an event
        ti, ei, ri = t[i], e[i], rs[i]
        tj, ej, rj = t, e, rs
        comp = ((ti < tj) & (ei == 1)) | ((tj < ti) & (ej == 1))
        comparable_per_i[i] = comp.sum()
        # concordant: shorter-time subject has higher risk score
        case_i = (ti < tj) & (ei == 1)
        case_j = (tj < ti) & (ej == 1)
        conc = ((case_i & (ri > rj)).astype(float)
                + (case_j & (rj > ri)).astype(float)
                + 0.5 * (case_i & (ri == rj)).astype(float)
                + 0.5 * (case_j & (rj == ri)).astype(float))
        concordant_per_i[i] = conc.sum()

    total_pairs = comparable_per_i.sum() / 2.0  # each pair counted twice
    if total_pairs <= 0:
        return c, np.nan, np.nan, np.nan, np.nan
    p_i = np.full(n, np.nan, dtype=float)
    np.divide(
        concordant_per_i,
        comparable_per_i,
        out=p_i,
        where=comparable_per_i > 0,
    )
    p_i = p_i[~np.isnan(p_i)]
    if len(p_i) < 2:
        se = np.nan
    else:
        se = np.std(p_i, ddof=1) / np.sqrt(len(p_i))
    lower = c - 1.96 * se if not np.isnan(se) else np.nan
    upper = c + 1.96 * se if not np.isnan(se) else np.nan
    if np.isnan(se) or se == 0:
        pval = np.nan
    else:
        z = (c - 0.5) / se
        # sf is numerically stable for very large |z|, unlike 1 - cdf.
        pval = 2 * stats.norm.sf(abs(z))
    return c, se, lower, upper, pval


def fit_cox_and_summary(meta: pd.DataFrame, formula_terms: List[str]):
    df = meta[formula_terms + ["time", "event"]].copy()
    cat_cols = [c for c in formula_terms if df[c].dtype == object
                or str(df[c].dtype).startswith("category")]
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    df = df.dropna()

    cph = CoxPHFitter()
    cph.fit(df, duration_col="time", event_col="event")
    fp = cph.predict_partial_hazard(df).apply(np.log).values  # linear predictor
    summary = cph.summary
    c_index = cph.concordance_index_
    # SE of c-index from Cox concordance (lifelines doesn't expose it; use Noether)
    _, c_index_se, _, _, _ = concordance_noether(fp, df["time"].values, df["event"].values)
    # log-rank-like score test p-value from lifelines log-likelihood ratio test
    lrt = cph.log_likelihood_ratio_test()
    p_logrank = lrt.p_value
    return cph, summary, fp, c_index, c_index_se, p_logrank, df


def forest_plot(summary: pd.DataFrame, title: str, out_path: str) -> None:
    """Minimal HR forest plot: HR with 95% CI per covariate."""
    hr = summary["exp(coef)"].values
    lo = summary["exp(coef) lower 95%"].values
    hi = summary["exp(coef) upper 95%"].values
    pvals = summary["p"].values
    labels = summary.index.tolist()
    n = len(labels)

    fig, ax = plt.subplots(figsize=(10, max(2.5, 0.6 * n + 1.5)))
    y = np.arange(n)[::-1]
    ax.errorbar(hr, y, xerr=[hr - lo, hi - hr], fmt="o", color="black",
                ecolor="black", capsize=3, lw=1)
    ax.axvline(1.0, color="grey", linestyle="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xscale("log")
    ax.set_xlabel("Hazard ratio (95% CI)")
    ax.set_title(title)
    for yi, h, l, u, p in zip(y, hr, lo, hi, pvals):
        ax.text(ax.get_xlim()[1], yi,
                f"  HR={h:.2f} ({l:.2f}-{u:.2f}) p={p:.2g}",
                va="center", ha="left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def km_plot(df: pd.DataFrame, group_col: str, time_col: str, event_col: str,
            title: str, out_path: str) -> None:
    """KM curves with log-rank p-value, time scaled to years (R divides by 12)."""
    fig, ax = plt.subplots(figsize=(4, 4))
    palette = {"High risk group": "#E7B800", "Low risk group": "#2E9FDF"}
    groups = df[group_col].unique()
    kmf = KaplanMeierFitter()
    for g in groups:
        sub = df[df[group_col] == g]
        kmf.fit(sub[time_col].astype(float) / 12.0,
                sub[event_col].astype(int),
                label=g.replace(" risk group", " risk"))
        kmf.plot_survival_function(ax=ax, ci_show=False,
                                    color=palette.get(g, "black"))
    if len(groups) == 2:
        a = df[df[group_col] == groups[0]]
        b = df[df[group_col] == groups[1]]
        lr = logrank_test(a[time_col].astype(float) / 12.0,
                          b[time_col].astype(float) / 12.0,
                          a[event_col].astype(int),
                          b[event_col].astype(int))
        ax.text(0.05, 0.05, f"p = {lr.p_value:.3g}", transform=ax.transAxes)
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Survival probability")
    ax.set_title(title)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------- main per-cancer pipeline ----------

def load_cancer_data(cfg: CancerCfg, paths: argparse.Namespace):
    """Reproduce the R script's two-column score loading and FTPM grouping."""
    cancer_type = cfg.name
    cancer_full = f"TCGA-{cancer_type}"
    score_path = paths.score_template.format(cancer=cancer_type, fold=cfg.fold)
    sid_path = paths.sid_template.format(cancer=cancer_type, fold=cfg.fold)
    meta_path = paths.meta_template.format(cancer=cancer_full)

    pre_geneformer = pd.read_csv(score_path, sep=r"\s+", header=None)
    val_geneformer = pd.read_csv(sid_path, sep=r"\s+", header=None)
    group_score = pre_geneformer.iloc[:, 0].to_numpy(dtype=float)
    continuous_col = 1 if pre_geneformer.shape[1] >= 2 else 0
    continuous_score = pre_geneformer.iloc[:, continuous_col].to_numpy(dtype=float)
    cutoff = np.quantile(group_score, cfg.quantile)
    condition = group_score > cutoff if cfg.comparison == "gt" else group_score < cutoff
    groups = np.full(len(group_score), cfg.initial_group, dtype=object)
    groups[condition] = cfg.replacement_group

    meta = pd.read_csv(meta_path)
    if len(val_geneformer) != len(pre_geneformer):
        raise ValueError(
            f"score/sample-id row mismatch: {len(pre_geneformer)} != {len(val_geneformer)}")
    sid_to_pos = {str(sid): idx for idx, sid in enumerate(val_geneformer.iloc[:, 0])}
    pos = meta["Tumor_Sample_Barcode"].astype(str).map(sid_to_pos)
    meta["pre_FTPM"] = pos.map(lambda p: float(continuous_score[int(p)])
                                if pd.notna(p) else np.nan)
    meta["FTPM"] = pos.map(lambda p: groups[int(p)] if pd.notna(p) else np.nan)
    meta = meta[meta["FTPM"].notna()].copy()
    return meta, cancer_full


def run_one_cancer(cfg: CancerCfg,
                   paths: argparse.Namespace,
                   res_base: pd.DataFrame,
                   res_tmb: pd.DataFrame,
                   res_ftpm: pd.DataFrame) -> None:
    print(f"=== processing {cfg.name} ===")
    meta, cancer_full = load_cancer_data(cfg, paths)

    # ---- 1.1 baseline + TMB + FTPM ----
    if cfg.baseline == "full":
        terms = ["age_group", "gender", "TMB", "FTPM"]
    else:
        terms = ["age_group", "TMB", "FTPM"]
    _, summary, fp, c_idx, c_se, p_lr, df = fit_cox_and_summary(meta, terms)
    forest_plot(summary,
                f"Hazard ratio of baseline + TMB + FTPM in {cancer_full}",
                os.path.join(paths.fig_dir, f"fig2.forest_baseline_TMB_FTPM_{cancer_full}.pdf"))

    res_base.loc[cfg.name, "c_index1"] = c_idx
    res_base.loc[cfg.name, "c_index1_se"] = c_se
    res_base.loc[cfg.name, "p_logrank1"] = p_lr
    c2, se2, lo2, hi2, p2 = concordance_noether(
        fp, df["time"].values, df["event"].values)
    res_base.loc[cfg.name, "c_index2"] = c2
    res_base.loc[cfg.name, "c_index2_se"] = se2
    res_base.loc[cfg.name, "c_index2_lower"] = lo2
    res_base.loc[cfg.name, "c_index2_upper"] = hi2
    res_base.loc[cfg.name, "p_logrank2"] = p2


    km_df = meta.loc[df.index, ["Tumor_Sample_Barcode", "event", "time"]].copy()
    km_df.columns = ["sample_ids", "OS.event", "OS.time"]
    km_df["pre"] = fp
    q50 = np.quantile(km_df["pre"].dropna(), 0.50)
    km_df["pre_group"] = np.where(km_df["pre"] > q50,
                                   "High risk group", "Low risk group")
    km_plot(km_df, "pre_group", "OS.time", "OS.event",
            f"KM curve (median split of Cox LP)\n{cancer_full}",
            os.path.join(paths.km_dir, f"fig1.KM_baseline_TMB_FTPM_{cancer_full}.pdf"))

    # ---- 1.2 TMB + FTPM ----
    _, summary, fp, c_idx, c_se, p_lr, df = fit_cox_and_summary(
        meta, ["TMB", "FTPM"])
    forest_plot(summary,
                f"Hazard ratio of TMB + FTPM in {cancer_full}",
                os.path.join(paths.fig_dir, f"fig2.forest_TMB_FTPM_{cancer_full}.pdf"))
    res_tmb.loc[cfg.name, "c_index1"] = c_idx
    res_tmb.loc[cfg.name, "c_index1_se"] = c_se
    res_tmb.loc[cfg.name, "p_logrank1"] = p_lr
    c2, se2, lo2, hi2, p2 = concordance_noether(
        fp, df["time"].values, df["event"].values)
    res_tmb.loc[cfg.name, "c_index2"] = c2
    res_tmb.loc[cfg.name, "c_index2_se"] = se2
    res_tmb.loc[cfg.name, "c_index2_lower"] = lo2
    res_tmb.loc[cfg.name, "c_index2_upper"] = hi2
    res_tmb.loc[cfg.name, "p_logrank2"] = p2

    # ---- 1.3 FTPM only ----
    _, summary, fp, c_idx, c_se, p_lr, df = fit_cox_and_summary(
        meta, ["FTPM"])
    forest_plot(summary,
                f"Hazard ratio of FTPM in {cancer_full}",
                os.path.join(paths.fig_dir, f"fig2.forest_FTPM_{cancer_full}.pdf"))
    res_ftpm.loc[cfg.name, "c_index1"] = c_idx
    res_ftpm.loc[cfg.name, "c_index1_se"] = c_se
    res_ftpm.loc[cfg.name, "p_logrank1"] = p_lr
    c2, se2, lo2, hi2, p2 = concordance_noether(
        fp, df["time"].values, df["event"].values)
    res_ftpm.loc[cfg.name, "c_index2"] = c2
    res_ftpm.loc[cfg.name, "c_index2_se"] = se2
    res_ftpm.loc[cfg.name, "c_index2_lower"] = lo2
    res_ftpm.loc[cfg.name, "c_index2_upper"] = hi2
    res_ftpm.loc[cfg.name, "p_logrank2"] = p2


def main(argv=None):
    warnings.warn(
        "This historical script fits and evaluates Cox models on the same "
        "patients. Do not use its C-index, AUC, or KM output as predictive "
        "performance. Use crossfit_multimodal_survival.py for revised results.",
        RuntimeWarning,
        stacklevel=2,
    )
    paths = build_arg_parser().parse_args(argv)

    Path(paths.fig_dir).mkdir(parents=True, exist_ok=True)
    Path(paths.km_dir).mkdir(parents=True, exist_ok=True)
    Path(paths.tbl_dir).mkdir(parents=True, exist_ok=True)

    # NaN makes failed/unprocessed cancers distinguishable from genuine zeros.
    res_base = pd.DataFrame(np.nan, index=CANCERS, columns=RESULT_COLUMNS)
    res_tmb = pd.DataFrame(np.nan, index=CANCERS, columns=RESULT_COLUMNS)
    res_ftpm = pd.DataFrame(np.nan, index=CANCERS, columns=RESULT_COLUMNS)

    for cfg in CONFIGS:
        try:
            run_one_cancer(cfg, paths, res_base, res_tmb, res_ftpm)
        except Exception as exc:
            print(f"[failed {cfg.name}] {type(exc).__name__}: {exc}")

    res_ftpm.to_csv(os.path.join(paths.tbl_dir, "table1.CI_p_FTPM.csv"))
    res_tmb.to_csv(os.path.join(paths.tbl_dir, "table1.CI_p_TMB_FTPM.csv"))
    res_base.to_csv(os.path.join(paths.tbl_dir,
                                 "table1.CI_p_baseline_TMB_FTPM.csv"))


if __name__ == "__main__":
    main()
