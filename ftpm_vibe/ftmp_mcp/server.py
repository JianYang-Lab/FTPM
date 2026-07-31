"""FastMCP server exposing FTPM model and analysis tools."""

from mcp.server.fastmcp import FastMCP
from typing import Optional

from .tools import (
    check_ftmp,
    run_cox_2048_brca,
    run_cox_4096_brca,
    run_cox_2048_pan_cancer,
    run_cox_4096_pan_cancer,
    run_cox_cancer_4096_brca,
    run_cox_cancer_4096_pan_cancer,
    run_forest_ci_ftpm_tmb_clinic,
    run_forest_km_ftpm_tmb_clinic,
)
from .docs import search_docs

mcp = FastMCP(
    "ftmp",
    description="MCP server for FTPM cancer prognosis training and downstream analysis",
)


@mcp.tool()
def check_ftmp_installation() -> str:
    """Check FTPM environment: Python, GPU, training/analysis dependencies, and scripts.

    Always run this first before any training tool to verify the environment is ready.
    Returns versions of all dependencies and GPU VRAM information.
    """
    return check_ftmp()


@mcp.tool()
def run_ftmp_cox_2048_brca(
    expr_file: str,
    clinic_file: str,
    pretrained_model_dir: str,
    out: str,
    args: Optional[list[str]] = None,
) -> str:
    """Run FTPM-2048-BRCA: single-cancer survival prediction with 2048-token Geneformer and mean pooling.

    GPU requirement: >= 40 GB VRAM.
    Default hyperparameters: freeze_layers=4, batch_size=8, epochs=50, max_lr=5e-5.
    Uses 5-fold stratified cross-validation with Cox partial likelihood loss.

    Data format:
    - expr_file: Tab-separated gene expression tokens (2048 columns, no header, one row per sample)
    - clinic_file: Tab-separated with columns: sample_id, col2, col3, event(0/1), time_in_days
    - pretrained_model_dir: Path to geneformer-12L-30M model directory
    - out: Output directory (creates freeze{N}_bs{B}/ subdir with fold results and FINAL/)

    Override defaults via args, e.g.: args=["--freeze_layers", "6", "--epochs", "30", "--max_lr", "1e-5"]
    """
    return run_cox_2048_brca(expr_file, clinic_file, pretrained_model_dir, out, args)


@mcp.tool()
def run_ftmp_cox_4096_brca(
    expr_file: str,
    clinic_file: str,
    pretrained_model_dir: str,
    out: str,
    args: Optional[list[str]] = None,
) -> str:
    """Run FTPM-4096-BRCA: single-cancer survival prediction with 4096-token Geneformer and attention pooling.

    GPU requirement: >= 80 GB VRAM.
    Default hyperparameters: freeze_layers=2, batch_size=4, epochs=30, max_lr=5e-5.
    Uses 5-fold stratified cross-validation with Cox partial likelihood loss.

    IMPORTANT: Clinical file column order differs from 2048 variant!
    Data format:
    - expr_file: Tab-separated gene expression tokens (4096 columns, no header, one row per sample)
    - clinic_file: Tab-separated with columns: col1, event(0/1), sample_id, time_in_days
    - pretrained_model_dir: Path to gf-12L-95M-i4096 model directory
    - out: Output directory

    Override defaults via args, e.g.: args=["--freeze_layers", "4", "--epochs", "20"]
    """
    return run_cox_4096_brca(expr_file, clinic_file, pretrained_model_dir, out, args)


@mcp.tool()
def run_ftmp_cox_2048_pan_cancer(
    data_root: str,
    pretrained_model_dir: str,
    out: str,
    cancer_types: Optional[str] = None,
    args: Optional[list[str]] = None,
) -> str:
    """Run FTPM-2048-Pan: pan-cancer survival prediction across 20 TCGA types with mean pooling.

    GPU requirement: >= 40 GB VRAM.
    Default hyperparameters: freeze_layers=4, batch_size=8, epochs=50, max_lr=5e-5.
    Processes each cancer type independently with 5-fold CV.

    Data format:
    - data_root: Directory containing TCGA-{CANCER}/ subdirs, each with:
        - {CANCER}_expr_token_2048_without_colnames.txt
        - {CANCER}_sur_clinic_lnc_gene_without_colnames.txt
    - pretrained_model_dir: Path to geneformer-12L-30M model directory
    - out: Output directory (creates TCGA-{CANCER}/freeze{N}_bs{B}/ per cancer type)
    - cancer_types: Comma-separated list, e.g. "BRCA,LUAD,KIRC" (default: all 20 types)

    Supported cancer types: BRCA, KIRC, LUSC, LUAD, OV, GBM, LAML, PRAD, THCA, HNSC,
    COAD, LGG, STAD, LIHC, SKCM, BLCA, CESC, SARC, ESCA, PAAD

    Override defaults via args, e.g.: args=["--freeze_layers", "6", "--epochs", "30"]
    """
    return run_cox_2048_pan_cancer(data_root, pretrained_model_dir, out, cancer_types, args)


@mcp.tool()
def run_ftmp_cox_4096_pan_cancer(
    data_root: str,
    pretrained_model_dir: str,
    out: str,
    cancer_types: Optional[str] = None,
    args: Optional[list[str]] = None,
) -> str:
    """Run FTPM-4096-Pan: pan-cancer survival prediction with attention pooling.

    GPU requirement: >= 80 GB VRAM.
    Default hyperparameters: freeze_layers=2, batch_size=4, epochs=30, max_lr=5e-5.
    Processes each cancer type independently with 5-fold CV.

    Data format:
    - data_root: Directory containing TCGA-{CANCER}/ subdirs, each with:
        - {CANCER}_expr_token_4096_without_colnames.txt
        - {CANCER}_sur_clinic_lnc_gene_without_colnames.txt
    - pretrained_model_dir: Path to gf-12L-95M-i4096 model directory
    - out: Output directory
    - cancer_types: Comma-separated list (default: all 20 types)

    Override defaults via args, e.g.: args=["--freeze_layers", "4", "--epochs", "20"]
    """
    return run_cox_4096_pan_cancer(data_root, pretrained_model_dir, out, cancer_types, args)


@mcp.tool()
def run_ftmp_cox_cancer_4096_brca(
    expr_file: str,
    clinic_file: str,
    pretrained_model_dir: str,
    out: str,
    args: Optional[list[str]] = None,
) -> str:
    """Run CLcancer-4096-BRCA: single-cancer survival prediction with attention pooling and early stopping.

    GPU requirement: >= 80 GB VRAM.
    Default hyperparameters: freeze_layers=8, batch_size=4, epochs=40, max_lr=5e-5,
    patience=5, es_threshold=0.001.
    Uses early stopping on validation loss to prevent overfitting. Final model uses
    average best epoch from CV folds.

    IMPORTANT: Clinical file column order: col1, event(0/1), sample_id, time_in_days
    Data format:
    - expr_file: Tab-separated gene expression tokens (4096 columns, no header, one row per sample)
    - clinic_file: Tab-separated with columns: col1, event(0/1), sample_id, time_in_days
    - pretrained_model_dir: Path to gf-12L-95M-i4096_CLcancer model directory
    - out: Output directory

    Override defaults via args, e.g.: args=["--patience", "10", "--es_threshold", "0.0005"]
    """
    return run_cox_cancer_4096_brca(expr_file, clinic_file, pretrained_model_dir, out, args)


@mcp.tool()
def run_ftmp_cox_cancer_4096_pan_cancer(
    data_root: str,
    pretrained_model_dir: str,
    out: str,
    cancer_types: Optional[str] = None,
    args: Optional[list[str]] = None,
) -> str:
    """Run CLcancer-4096-Pan: pan-cancer survival prediction with attention pooling and early stopping.

    GPU requirement: >= 80 GB VRAM.
    Default hyperparameters: freeze_layers=8, batch_size=4, epochs=40, max_lr=5e-5,
    patience=5, es_threshold=0.001.
    Uses early stopping on validation loss to prevent overfitting. Final model uses
    average best epoch from CV folds.

    Data format:
    - data_root: Directory containing TCGA-{CANCER}/ subdirs, each with:
        - {CANCER}_expr_token_4096_without_colnames.txt
        - {CANCER}_sur_clinic_lnc_gene_without_colnames.txt
    - pretrained_model_dir: Path to gf-12L-95M-i4096_CLcancer model directory
    - out: Output directory
    - cancer_types: Comma-separated list (default: all 20 types)

    Override defaults via args, e.g.: args=["--patience", "10", "--es_threshold", "0.0005"]
    """
    return run_cox_cancer_4096_pan_cancer(data_root, pretrained_model_dir, out, cancer_types, args)


@mcp.tool()
def run_ftmp_forest_ci_analysis(
    score_template: str,
    sid_template: str,
    meta_template: str,
    fig_dir: str,
    km_dir: str,
    tbl_dir: str,
) -> str:
    """Run the three-model downstream forest/KM/C-index analysis for 16 TCGA cancers.

    Models:
    - baseline + TMB + categorical FTPM risk group
    - TMB + categorical FTPM risk group
    - categorical FTPM risk group only

    Input templates:
    - score_template: OOF risk path containing {cancer}; optional {fold}
    - sid_template: matching OOF sample-ID path containing {cancer}; optional {fold}
    - meta_template: clinical/TMB CSV path where {cancer} expands to TCGA-<type>

    Required clinical columns: Tumor_Sample_Barcode, time, event, age_group, TMB;
    gender is also required except for the BRCA and OV baseline models.
    Outputs: three forest PDFs per cancer, one KM PDF per cancer, and three CSV tables.
    """
    return run_forest_ci_ftpm_tmb_clinic(
        score_template, sid_template, meta_template, fig_dir, km_dir, tbl_dir
    )


@mcp.tool()
def run_ftmp_forest_km_clinic_analysis(
    score_template: str,
    sid_template: str,
    meta_template: str,
    fig_dir: str,
    km_dir: str,
    tbl_dir: str,
) -> str:
    """Run the four-model downstream forest/KM/C-index analysis for 16 TCGA cancers.

    Includes all three models from run_ftmp_forest_ci_analysis plus:
    - baseline clinical covariates + categorical FTPM risk group (without TMB)

    The historical filename contains "ROC", but the source analysis does not
    calculate ROC/AUC. Outputs: four forest PDFs per cancer, one KM PDF per
    cancer, and the same three R-compatible CSV summary tables.
    """
    return run_forest_km_ftpm_tmb_clinic(
        score_template, sid_template, meta_template, fig_dir, km_dir, tbl_dir
    )


@mcp.tool()
def search_ftmp_docs(query: str) -> str:
    """Search FTPM README documentation for a keyword or phrase.

    Returns up to 20 matching lines with context. Useful for looking up:
    - Parameter descriptions and defaults
    - Data format specifications
    - Installation instructions
    - Output directory structure
    - Supported cancer types
    - Citation information
    """
    return search_docs(query)


def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
