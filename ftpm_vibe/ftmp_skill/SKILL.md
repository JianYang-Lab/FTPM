# FTMP Skill Guide

## Description

FTPM fine-tunes Geneformer for Cox survival prediction on TCGA cancer data and provides downstream forest/KM/C-index analyses. This skill enables Claude to run FTPM workflows via MCP tools.

## When to Activate

Trigger this skill when the user mentions any of:
- Cancer survival prediction / prognosis
- Cox regression / Cox proportional hazards with gene expression
- Geneformer fine-tuning for cancer
- FTMP
- TCGA survival analysis
- Pan-cancer survival modeling

## Available MCP Tools

| Tool | Purpose |
|------|---------|
| `check_ftmp_installation` | Verify environment (Python, torch, CUDA, geneformer, scripts) |
| `run_ftmp_cox_2048_brca` | Single-cancer BRCA, 2048 tokens, mean pooling |
| `run_ftmp_cox_4096_brca` | Single-cancer BRCA, 4096 tokens, attention pooling |
| `run_ftmp_cox_2048_pan_cancer` | Pan-cancer (20 types), 2048 tokens, mean pooling |
| `run_ftmp_cox_4096_pan_cancer` | Pan-cancer (20 types), 4096 tokens, attention pooling |
| `run_ftmp_cox_cancer_4096_brca` | Single-cancer BRCA, 4096 tokens, attention pooling, nested CV |
| `run_ftmp_cox_cancer_4096_pan_cancer` | Pan-cancer, 4096 tokens, attention pooling, nested CV |
| `run_ftmp_forest_ci_analysis` | 16-cancer downstream analysis with three Cox model specifications |
| `run_ftmp_forest_km_clinic_analysis` | 16-cancer downstream analysis with four Cox model specifications |
| `search_ftmp_docs` | Search README documentation |

## Pre-flight Check

**Always run `check_ftmp_installation` first** before any training tool. Verify:
1. PyTorch is installed with CUDA support
2. GPU VRAM is sufficient (>= 40 GB for 2048 models, >= 80 GB for 4096 models)
3. `geneformer` and `scikit-survival` are installed
4. Model scripts exist at the expected paths

## Model Selection Guide

Choose the model based on two factors:

### By Cancer Scope
- **Single cancer (BRCA only)**: Use `run_ftmp_cox_2048_brca`, `run_ftmp_cox_4096_brca`, or `run_ftmp_cox_cancer_4096_brca`
  - Requires `--expr_file` and `--clinic_file` (individual files)
- **Pan-cancer (up to 20 TCGA types)**: Use `run_ftmp_cox_2048_pan_cancer`, `run_ftmp_cox_4096_pan_cancer`, or `run_ftmp_cox_cancer_4096_pan_cancer`
  - Requires `--data_root` (directory with TCGA-{CANCER}/ subdirs)
  - Optionally filter with `--cancer_types BRCA,LUAD,KIRC`

### By GPU VRAM
- **40 GB GPU** (e.g., A100 40GB): Use 2048-token models only
- **80 GB GPU** (e.g., A100 80GB, H100): Can use either 2048 or 4096-token models

### Nested cross-validation

All six training tools use independent five-fold outer evaluation and three-fold
inner tuning per cancer. Choose the model matching the checkpoint and token
dictionary. Both 4096-token variants use attention pooling. CLcancer requires
its own checkpoint. The default grid entails 605 model fits per cancer.

## Data Format Requirements

### Gene Expression Token File
- Tab-separated values, **no column headers**
- Each column is one patient. Rows are 2048 or 4096 token positions.
- File naming: `expr_token_2048_without_colnames.txt` or `expr_token_4096_without_colnames.txt`

### Clinical Survival File

**IMPORTANT: Column order differs between scripts!**

- **2048-BRCA** (`FTPM_2048_brca.py`):
  `sample_id \t col2 \t col3 \t event(0/1) \t time_in_days`
  - Event is column index 3, time is column index 4

- **4096-BRCA** (`FTPM_4096_brca.py`):
  `col1 \t event(0/1) \t sample_id \t time_in_days`
  - Event is column index 1, time is column index 3

- **Pan-cancer models** (both 2048 and 4096):
  `col1 \t event(0/1) \t sample_id \t time_in_days`
  - Same format as 4096-BRCA

### Pan-Cancer Directory Structure
```
data_root/
├── TCGA-BRCA/
│   ├── BRCA_expr_token_2048_without_colnames.txt
│   └── BRCA_sur_clinic_lnc_gene_without_colnames.txt
├── TCGA-KIRC/
│   ├── KIRC_expr_token_2048_without_colnames.txt
│   └── KIRC_sur_clinic_lnc_gene_without_colnames.txt
└── ... (20 cancer types)
```

## How to Pass Hyperparameters

Use the `args` parameter as a list of strings:

```python
args=["--batch-sizes", "2,4", "--freeze-layers-grid", "0,3,6"]
```

Default settings are batches 2, 4, 8, 16 and freezing depths 0–6, 8, 10, 12,
30 epochs, learning rate 5e-5, gradient accumulation 2 and seed 42.
Each outer training set selects its own pair by inner 3/5-year mean AUC.
Use a fresh output directory per model. Pan-cancer results go under TCGA-{CANCER}.

## Results Interpretation

Use nested_performance_summary.csv and outer_fold_metrics.csv for C-index
and 1/3/5/10/15-year AUC. Check survival_horizon_support.csv for sparse horizons.
Use the training-derived risk groups in nested_oof_predictions.csv. The two
historical forest tools fit and score the same patients. For held-out multimodal
evaluation use scripts/crossfit_multimodal_survival.py as described in README.

## Supported Cancer Types

All 20 TCGA cancer types for pan-cancer models:

BRCA, KIRC, LUSC, LUAD, OV, GBM, LAML, PRAD, THCA, HNSC, COAD, LGG, STAD, LIHC, SKCM, BLCA, CESC, SARC, ESCA, PAAD

## Documentation Lookup

Use `search_ftmp_docs` to search the README for:
- Parameter descriptions: `search_ftmp_docs("freeze_layers")`
- Data format details: `search_ftmp_docs("clinical file")`
- Output structure: `search_ftmp_docs("output")`
- Installation steps: `search_ftmp_docs("installation")`
- Cancer types: `search_ftmp_docs("cancer types")`

## Workflow Example

```
1. User: "Run FTMP survival prediction on BRCA data"

2. Claude runs: check_ftmp_installation
   → Verify GPU, dependencies, scripts

3. Claude asks user for:
   - Path to expression token file
   - Path to clinical file
   - Path to pretrained Geneformer model
   - Desired output directory
   - GPU VRAM (to select 2048 vs 4096 model)

4. Claude runs: run_ftmp_cox_2048_brca (or 4096)
   → Training proceeds with 5 × 3 nested CV

5. Claude reads output metrics and interprets results
```
