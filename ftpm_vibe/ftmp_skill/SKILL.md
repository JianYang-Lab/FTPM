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
| `run_ftmp_cox_cancer_4096_brca` | Single-cancer BRCA, 4096 tokens, attention pooling, early stopping |
| `run_ftmp_cox_cancer_4096_pan_cancer` | Pan-cancer, 4096 tokens, attention pooling, early stopping |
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
  - CLcancer variant adds early stopping for more robust model selection
- **Pan-cancer (up to 20 TCGA types)**: Use `run_ftmp_cox_2048_pan_cancer`, `run_ftmp_cox_4096_pan_cancer`, or `run_ftmp_cox_cancer_4096_pan_cancer`
  - Requires `--data_root` (directory with TCGA-{CANCER}/ subdirs)
  - Optionally filter with `--cancer_types BRCA,LUAD,KIRC`
  - CLcancer variant adds early stopping

### By GPU VRAM
- **40 GB GPU** (e.g., A100 40GB): Use 2048-token models only
- **80 GB GPU** (e.g., A100 80GB, H100): Can use either 2048 or 4096-token models

### Quick Decision Tree
```
Is it single-cancer (BRCA)?
├── Yes → Need early stopping?
│         ├── Yes → run_ftmp_cox_cancer_4096_brca (GPU >= 80GB)
│         └── No  → GPU >= 80GB? → Yes → run_ftmp_cox_4096_brca (better accuracy)
│                                 → No  → run_ftmp_cox_2048_brca
└── No (pan-cancer) → Need early stopping?
                      ├── Yes → run_ftmp_cox_cancer_4096_pan_cancer (GPU >= 80GB)
                      └── No  → GPU >= 80GB? → Yes → run_ftmp_cox_4096_pan_cancer
                                              → No  → run_ftmp_cox_2048_pan_cancer
```

## Data Format Requirements

### Gene Expression Token File
- Tab-separated values, **no column headers**
- Each row = one sample, each column = a gene token ID (integer)
- 2048 columns for 2048-token models, 4096 columns for 4096-token models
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
# Example: override freeze_layers and epochs
args=["--freeze_layers", "6", "--epochs", "30", "--max_lr", "1e-5"]

# Example: early stopping parameters (CLcancer models only)
args=["--patience", "10", "--es_threshold", "0.0005"]
```

### Default Hyperparameters by Model

| Parameter | FTPM-2048-BRCA | FTPM-4096-BRCA | FTPM-2048-Pan | FTPM-4096-Pan | CLcancer-4096-BRCA | CLcancer-4096-Pan |
|-----------|:---:|:---:|:---:|:---:|:---:|:---:|
| `freeze_layers` | 4 | 2 | 4 | 2 | 8 | 8 |
| `geneformer_batch_size` | 8 | 4 | 8 | 4 | 4 | 4 |
| `epochs` | 50 | 30 | 50 | 30 | 40 | 40 |
| `max_lr` | 5e-5 | 5e-5 | 5e-5 | 5e-5 | 5e-5 | 5e-5 |
| `warmup_ratio` | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |
| `weight_decay` | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |
| `n_splits` | 5 | 5 | 5 | 5 | 5 | 5 |
| `patience` | — | — | — | — | 5 | 5 |
| `es_threshold` | — | — | — | — | 0.001 | 0.001 |

## Results Interpretation

### C-index (Harrell's Concordance Index)
- **> 0.7**: Good discriminative ability
- **0.6–0.7**: Moderate, potentially useful
- **0.5–0.6**: Poor, near random
- **< 0.5**: Inverted predictions (risk sign flip may have failed)

### Time-dependent AUC
- Evaluated at 1, 3, 5, 10, and 15-year horizons
- Short-term (1yr, 3yr) AUC tends to be higher for aggressive cancers
- Long-term (10yr, 15yr) AUC may be NaN if follow-up is insufficient

### Overfitting Detection
Compare OOF (out-of-fold) metrics vs FINAL (apparent) metrics:
- **Small gap** (< 0.05 C-index): Well-calibrated model
- **Moderate gap** (0.05–0.15): Some overfitting, consider more regularization
- **Large gap** (> 0.15): Significant overfitting — increase `freeze_layers`, reduce `epochs`, or add early stopping

The FINAL metrics use training data for both fitting and evaluation (data leakage) and should **never be reported** as model performance. Always report OOF metrics.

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
   → Training proceeds with 5-fold CV

5. Claude reads output metrics and interprets results
```
