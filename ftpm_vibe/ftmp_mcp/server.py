"""FastMCP server exposing FTMP model tools for Claude Code."""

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
)
from .docs import search_docs

mcp = FastMCP(
    "ftmp",
    description="MCP server for FTMP: Fine-Tuning Models for Cancer Prognosis using Geneformer",
)


@mcp.tool()
def check_ftmp_installation() -> str:
    """Check FTMP environment: Python, PyTorch, CUDA/GPU, geneformer, scikit-survival, and script availability.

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
def search_ftmp_docs(query: str) -> str:
    """Search FTMP README documentation for a keyword or phrase.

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
