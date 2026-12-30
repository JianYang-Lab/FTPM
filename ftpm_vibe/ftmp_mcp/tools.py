"""Subprocess wrappers for invoking FTPM training and analysis scripts."""

import subprocess
import sys
from pathlib import Path
from typing import Optional

# FTPM project root: tools.py -> ftmp_mcp/ -> ftmp_vibe/ -> FTPM/
FTPM_ROOT = Path(__file__).resolve().parent.parent.parent

SCRIPTS = {
    "ftpm_2048_brca": "FTPM_2048_brca.py",
    "ftpm_4096_brca": "FTPM_4096_brca.py",
    "ftpm_2048_pan_cancer": "FTPM_2048_pan-caner.py",
    "ftpm_4096_pan_cancer": "FTPM_4096_pan-caner.py",
    "ftpm_cancer_4096_brca": "FTPM_cancer_4096_brca.py",
    "ftpm_cancer_4096_pan_cancer": "FTPM_cancer_4096_pan-caner.py",
    "forest_ci_ftpm_tmb_clinic": "forest_CI_p_FTPM_TMB_clinic.py",
    "forest_km_ftpm_tmb_clinic": "forest_KM_ROC_CI_p_FTPM_TMB_clinic.py",
    "ftpm_nested_cv": "FTPM_nested_cv.py",
    "audit_clean_survival_pair": "audit_clean_survival_pair.py",
    "ftpm_predict_external": "FTPM_predict_external.py",
    "crossfit_multimodal_survival": "crossfit_multimodal_survival.py",
}

# 脚本目录
SCRIPTS_DIR = FTPM_ROOT / "scripts"


def run_command(cmd: list[str]) -> str:
    """Run a command via subprocess and return combined stdout/stderr.

    No timeout is set because model training can run for hours.
    """
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=str(FTPM_ROOT),
    )
    output = ""
    if result.stdout:
        output += result.stdout
    if result.stderr:
        output += "\n--- stderr ---\n" + result.stderr
    if result.returncode != 0:
        output += f"\n[Process exited with code {result.returncode}]"
    return output.strip()


def check_ftmp() -> str:
    """Check whether the FTPM environment is properly set up."""
    lines = []

    # Python
    lines.append(f"Python: {sys.executable} ({sys.version.split()[0]})")

    # torch + CUDA
    try:
        import torch
        lines.append(f"PyTorch: {torch.__version__}")
        if torch.cuda.is_available():
            lines.append(f"CUDA: {torch.version.cuda} ({torch.cuda.get_device_name(0)})")
            vram = torch.cuda.get_device_properties(0).total_mem / (1024**3)
            lines.append(f"GPU VRAM: {vram:.1f} GB")
        else:
            lines.append("CUDA: NOT available")
    except ImportError:
        lines.append("PyTorch: NOT installed")

    # geneformer
    try:
        import geneformer
        lines.append(f"geneformer: installed ({getattr(geneformer, '__version__', 'unknown version')})")
    except ImportError:
        lines.append("geneformer: NOT installed")

    # scikit-survival
    try:
        import sksurv
        lines.append(f"scikit-survival: {getattr(sksurv, '__version__', 'installed')}")
    except ImportError:
        lines.append("scikit-survival: NOT installed")

    # Downstream forest/KM analysis dependencies
    for module_name in ("pandas", "numpy", "scipy", "lifelines", "matplotlib"):
        try:
            module = __import__(module_name)
            version = getattr(module, "__version__", "installed")
            lines.append(f"{module_name}: {version}")
        except ImportError:
            lines.append(f"{module_name}: NOT installed")

    # Scripts
    lines.append(f"\nFTPM root: {FTPM_ROOT}")
    for key, filename in SCRIPTS.items():
        path = SCRIPTS_DIR / filename
        status = "OK" if path.exists() else "MISSING"
        lines.append(f"  {key}: scripts/{filename} [{status}]")

    return "\n".join(lines)


def run_cox_2048_brca(
    expr_file: str,
    clinic_file: str,
    pretrained_model_dir: str,
    out: str,
    args: Optional[list[str]] = None,
) -> str:
    """Run FTPM-2048-BRCA single-cancer survival model.

    Required args:
        expr_file: Path to gene expression token file (2048 rows, one column per sample, tab-separated, no header)
        clinic_file: Path to clinical file (sample_id, col2, col3, event, time)
        pretrained_model_dir: Path to Geneformer 2048-token pretrained model
        out: Output directory

    Optional args (passed as list of strings):
        e.g. ["--freeze_layers", "4", "--epochs", "50"]
    """
    script = SCRIPTS_DIR / SCRIPTS["ftpm_2048_brca"]
    cmd = [
        sys.executable, str(script),
        "--expr_file", expr_file,
        "--clinic_file", clinic_file,
        "--pretrained_model_dir", pretrained_model_dir,
        "--out", out,
    ]
    if args:
        cmd.extend(args)
    return run_command(cmd)


def run_cox_4096_brca(
    expr_file: str,
    clinic_file: str,
    pretrained_model_dir: str,
    out: str,
    args: Optional[list[str]] = None,
) -> str:
    """Run FTPM-4096-BRCA single-cancer survival model with attention pooling.

    Required args:
        expr_file: Path to gene expression token file (4096 rows, one column per sample, tab-separated, no header)
        clinic_file: Path to clinical file (col1, event, sample_id, time)
        pretrained_model_dir: Path to Geneformer 4096-token pretrained model
        out: Output directory

    Optional args (passed as list of strings):
        e.g. ["--freeze_layers", "2", "--epochs", "30"]
    """
    script = SCRIPTS_DIR / SCRIPTS["ftpm_4096_brca"]
    cmd = [
        sys.executable, str(script),
        "--expr_file", expr_file,
        "--clinic_file", clinic_file,
        "--pretrained_model_dir", pretrained_model_dir,
        "--out", out,
    ]
    if args:
        cmd.extend(args)
    return run_command(cmd)


def run_cox_2048_pan_cancer(
    data_root: str,
    pretrained_model_dir: str,
    out: str,
    cancer_types: Optional[str] = None,
    args: Optional[list[str]] = None,
) -> str:
    """Run FTPM-2048 pan-cancer survival model (20 TCGA cancer types).

    Required args:
        data_root: Root directory with TCGA-{CANCER}/ subdirs
        pretrained_model_dir: Path to Geneformer 2048-token pretrained model
        out: Output directory

    Optional args:
        cancer_types: Comma-separated cancer types (default: all 20)
        args: Additional CLI args, e.g. ["--freeze_layers", "4", "--epochs", "50"]
    """
    script = SCRIPTS_DIR / SCRIPTS["ftpm_2048_pan_cancer"]
    cmd = [
        sys.executable, str(script),
        "--data_root", data_root,
        "--pretrained_model_dir", pretrained_model_dir,
        "--out", out,
    ]
    if cancer_types:
        cmd.extend(["--cancer_types", cancer_types])
    if args:
        cmd.extend(args)
    return run_command(cmd)


def run_cox_4096_pan_cancer(
    data_root: str,
    pretrained_model_dir: str,
    out: str,
    cancer_types: Optional[str] = None,
    args: Optional[list[str]] = None,
) -> str:
    """Run FTPM-4096 pan-cancer survival model.

    Required args:
        data_root: Root directory with TCGA-{CANCER}/ subdirs
        pretrained_model_dir: Path to Geneformer 4096-token pretrained model
        out: Output directory

    Optional args:
        cancer_types: Comma-separated cancer types (default: all 20)
        args: Additional CLI args, e.g. ["--freeze_layers", "2", "--epochs", "30"]
    """
    script = SCRIPTS_DIR / SCRIPTS["ftpm_4096_pan_cancer"]
    cmd = [
        sys.executable, str(script),
        "--data_root", data_root,
        "--pretrained_model_dir", pretrained_model_dir,
        "--out", out,
    ]
    if cancer_types:
        cmd.extend(["--cancer_types", cancer_types])
    if args:
        cmd.extend(args)
    return run_command(cmd)


def run_cox_cancer_4096_brca(
    expr_file: str,
    clinic_file: str,
    pretrained_model_dir: str,
    out: str,
    args: Optional[list[str]] = None,
) -> str:
    """Run CLcancer-4096-BRCA single-cancer survival model with nested CV.

    Required args:
        expr_file: Path to gene expression token file (4096 rows, one column per sample, tab-separated, no header)
        clinic_file: Path to clinical file (col1, event, sample_id, time)
        pretrained_model_dir: Path to gf-12L-95M-i4096_CLcancer model directory
        out: Output directory

    Optional args (passed as list of strings):
        e.g. ["--batch-sizes", "2,4", "--freeze-layers-grid", "0,3,6"]
    """
    script = SCRIPTS_DIR / SCRIPTS["ftpm_cancer_4096_brca"]
    cmd = [
        sys.executable, str(script),
        "--expr_file", expr_file,
        "--clinic_file", clinic_file,
        "--pretrained_model_dir", pretrained_model_dir,
        "--out", out,
    ]
    if args:
        cmd.extend(args)
    return run_command(cmd)


def run_cox_cancer_4096_pan_cancer(
    data_root: str,
    pretrained_model_dir: str,
    out: str,
    cancer_types: Optional[str] = None,
    args: Optional[list[str]] = None,
) -> str:
    """Run CLcancer-4096 pan-cancer survival model with nested CV.

    Required args:
        data_root: Root directory with TCGA-{CANCER}/ subdirs
        pretrained_model_dir: Path to gf-12L-95M-i4096_CLcancer model directory
        out: Output directory

    Optional args:
        cancer_types: Comma-separated cancer types (default: all 20)
        args: Additional CLI args, e.g. ["--batch-sizes", "2,4", "--freeze-layers-grid", "0,3,6"]
    """
    script = SCRIPTS_DIR / SCRIPTS["ftpm_cancer_4096_pan_cancer"]
    cmd = [
        sys.executable, str(script),
        "--data_root", data_root,
        "--pretrained_model_dir", pretrained_model_dir,
        "--out", out,
    ]
    if cancer_types:
        cmd.extend(["--cancer_types", cancer_types])
    if args:
        cmd.extend(args)
    return run_command(cmd)


def _run_forest_analysis(
    script_key: str,
    score_template: str,
    sid_template: str,
    meta_template: str,
    fig_dir: str,
    km_dir: str,
    tbl_dir: str,
) -> str:
    """Run one downstream forest/KM analysis script."""
    script = SCRIPTS_DIR / SCRIPTS[script_key]
    cmd = [
        sys.executable,
        str(script),
        "--score-template",
        score_template,
        "--sid-template",
        sid_template,
        "--meta-template",
        meta_template,
        "--fig-dir",
        fig_dir,
        "--km-dir",
        km_dir,
        "--tbl-dir",
        tbl_dir,
    ]
    return run_command(cmd)


def run_forest_ci_ftpm_tmb_clinic(
    score_template: str,
    sid_template: str,
    meta_template: str,
    fig_dir: str,
    km_dir: str,
    tbl_dir: str,
) -> str:
    """Run the three-model, 16-cancer forest/KM/C-index analysis."""
    return _run_forest_analysis(
        "forest_ci_ftpm_tmb_clinic",
        score_template,
        sid_template,
        meta_template,
        fig_dir,
        km_dir,
        tbl_dir,
    )


def run_forest_km_ftpm_tmb_clinic(
    score_template: str,
    sid_template: str,
    meta_template: str,
    fig_dir: str,
    km_dir: str,
    tbl_dir: str,
) -> str:
    """Run the four-model, 16-cancer forest/KM/C-index analysis."""
    return _run_forest_analysis(
        "forest_km_ftpm_tmb_clinic",
        score_template,
        sid_template,
        meta_template,
        fig_dir,
        km_dir,
        tbl_dir,
    )
