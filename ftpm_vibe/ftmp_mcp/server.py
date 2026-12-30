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
    """Run BRCA nested CV with Geneformer V1 and mean pooling.

    Supply headerless tokens and clinical rows in the same patient order.
    Expression matrices have 2048 rows and one column per patient.
    Clinical columns for ID, event, time in days default to 1, 4, 5.
    Defaults: five outer folds, three inner folds, 30 epochs, 40 settings.
    Use args=["--batch-sizes", "2,4", "--freeze-layers-grid", "0,3,6"]
    to prespecify a smaller search. Output includes held-out risks and metrics.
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
    """Run BRCA nested CV with Geneformer V2 and attention pooling.

    Supply headerless tokens and clinical rows in the same patient order.
    Expression matrices have 4096 rows and one column per patient.
    Clinical columns for ID, event, time in days default to 3, 2, 4.
    Defaults: five outer folds, three inner folds, 30 epochs, 40 settings.
    Use args=["--batch-sizes", "2,4", "--freeze-layers-grid", "0,3,6"]
    to prespecify a smaller search. Output includes held-out risks and metrics.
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
    """Run per-cancer nested CV with Geneformer V1 and mean pooling.

    Use TCGA-{CANCER} subdirectories and comma-separated cancer_types.
    Expression matrices have 2048 rows and one column per patient.
    Clinical columns for ID, event, time in days default to 3, 2, 4.
    Defaults: five outer folds, three inner folds, 30 epochs, 40 settings.
    Use args=["--batch-sizes", "2,4", "--freeze-layers-grid", "0,3,6"]
    to prespecify a smaller search. Output includes held-out risks and metrics.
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
    """Run per-cancer nested CV with Geneformer V2 and attention pooling.

    Use TCGA-{CANCER} subdirectories and comma-separated cancer_types.
    Expression matrices have 4096 rows and one column per patient.
    Clinical columns for ID, event, time in days default to 3, 2, 4.
    Defaults: five outer folds, three inner folds, 30 epochs, 40 settings.
    Use args=["--batch-sizes", "2,4", "--freeze-layers-grid", "0,3,6"]
    to prespecify a smaller search. Output includes held-out risks and metrics.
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
    """Run BRCA nested CV with CLcancer and attention pooling.

    Supply headerless tokens and clinical rows in the same patient order.
    Expression matrices have 4096 rows and one column per patient.
    Clinical columns for ID, event, time in days default to 3, 2, 4.
    Defaults: five outer folds, three inner folds, 30 epochs, 40 settings.
    Use args=["--batch-sizes", "2,4", "--freeze-layers-grid", "0,3,6"]
    to prespecify a smaller search. Output includes held-out risks and metrics.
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
    """Run per-cancer nested CV with CLcancer and attention pooling.

    Use TCGA-{CANCER} subdirectories and comma-separated cancer_types.
    Expression matrices have 4096 rows and one column per patient.
    Clinical columns for ID, event, time in days default to 3, 2, 4.
    Defaults: five outer folds, three inner folds, 30 epochs, 40 settings.
    Use args=["--batch-sizes", "2,4", "--freeze-layers-grid", "0,3,6"]
    to prespecify a smaller search. Output includes held-out risks and metrics.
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
