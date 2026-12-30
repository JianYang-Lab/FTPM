<p align="center">
  <h1 align="center">FTPM: Fine-Tuning Pre-trained Model to advance precision prognosis</h1>
  <p align="center">
    A Cox survival analysis framework built on Geneformer for cancer prognosis prediction using gene expression data
  </p>
</p>

<div align="center">

| | |
|---|---|
| **Status** | [![Project Status][status-badge]][status-url] [![Maintenance][maintenance-badge]][maintenance-url] |
| **Activity** | [![GitHub commits][commits-badge]][commits-url] [![Last Commit][last-commit-badge]][last-commit-url] |
| **Community** | [![GitHub stars][stars-badge]][stars-url] [![GitHub forks][forks-badge]][forks-url] |
| **Downloads** | [![Downloads][downloads-badge]][downloads-url] |
| **License** | [![License: MIT][license-badge]][license-url] |
| **Platform** | [![Linux][linux-badge]][linux-url] |
| **Contribute** | [![Issues][issues-badge]][issues-url] [![PRs Welcome][pr-badge]][pr-url] |

</div>

[status-badge]: https://img.shields.io/badge/status-active-success.svg
[status-url]: https://github.com/JianYang-Lab/FTPM
[maintenance-badge]: https://img.shields.io/badge/Maintained%3F-yes-green.svg
[maintenance-url]: https://github.com/JianYang-Lab/FTPM/graphs/commit-activity
[commits-badge]: https://img.shields.io/github/commit-activity/m/JianYang-Lab/FTPM
[commits-url]: https://github.com/JianYang-Lab/FTPM/commits/main
[last-commit-badge]: https://img.shields.io/github/last-commit/JianYang-Lab/FTPM
[last-commit-url]: https://github.com/JianYang-Lab/FTPM/commits/main
[stars-badge]: https://img.shields.io/github/stars/JianYang-Lab/FTPM?style=social
[stars-url]: https://github.com/JianYang-Lab/FTPM/stargazers
[forks-badge]: https://img.shields.io/github/forks/JianYang-Lab/FTPM?style=social
[forks-url]: https://github.com/JianYang-Lab/FTPM/network/members
[downloads-badge]: https://img.shields.io/github/downloads/JianYang-Lab/FTPM/total
[downloads-url]: https://github.com/JianYang-Lab/FTPM/releases
[license-badge]: https://img.shields.io/badge/License-MIT-yellow.svg
[license-url]: https://opensource.org/licenses/MIT
[linux-badge]: https://img.shields.io/badge/platform-Linux-blue.svg
[linux-url]: https://www.linux.org/
[issues-badge]: https://img.shields.io/github/issues/JianYang-Lab/FTPM
[issues-url]: https://github.com/JianYang-Lab/FTPM/issues
[pr-badge]: https://img.shields.io/badge/PRs-welcome-brightgreen.svg
[pr-url]: https://github.com/JianYang-Lab/FTPM/pulls

---

FTPM fine-tunes [Geneformer](https://huggingface.co/ctheodoris/Geneformer)
to predict cancer survival from gene-expression tokens.

## Nested cross-validation (nested-CV)

All six single-cancer and pan-cancer training commands below now use the
[same nested-CV trainer](scripts/FTPM_nested_cv.py). Each cancer is analyzed
independently. The defaults match the [BRCA V1 workflow](docs/BRCA_V1.md).

1. Split patients into five outer folds stratified by event status.
2. Within each outer training set, use three inner folds to select batch size
   and freezing depth by mean time-dependent AUC at 3 and 5 years. The grid
   combines batches 2, 4, 8, 16 with depths 0, 1, 2, 3, 4, 5, 6, 8, 10, 12.
   Ties favor fewer frozen layers, then smaller batches.
3. Refit the winner on that outer training set. Derive risk direction,
   median cut-point and scale from its training scores. Apply them unchanged
   to the held-out patients. A risk above the training median is high.
4. Report outer-test C-index and 1-, 3-, 5-, 10- and 15-year AUC by fold,
   with mean and SD across folds. Use the stored out-of-fold (OOF) groups
   for Kaplan–Meier curves. Check case and control counts at each horizon.

All six commands use mini-batch Cox loss with Breslow ties, 30 fixed epochs,
a learning rate of 5e-5, gradient accumulation of 2 and seed 42. CLcancer
uses a cancer-specific checkpoint. Outer-test outcomes never control early
stopping. The six commands skip full-cohort deployment fitting. For the
separate V1 BS8/L3 refit and external inference see [the V1 guide](docs/BRCA_V1.md).

These defaults describe the current code. Historical results need a matching
nested run before they can be described as nested-CV estimates.

## Scripts

### Model training

| Script | Scope | Tokens | Pooling |
|---|---|---:|---|
| `FTPM_2048_brca.py` | BRCA | 2048 | Mean |
| `FTPM_4096_brca.py` | BRCA | 4096 | Attention |
| `FTPM_2048_pan-caner.py` | Pan-cancer | 2048 | Mean |
| `FTPM_4096_pan-caner.py` | Pan-cancer | 4096 | Attention |
| `FTPM_cancer_4096_brca.py` | BRCA with CLcancer | 4096 | Attention |
| `FTPM_cancer_4096_pan-caner.py` | Pan-cancer with CLcancer | 4096 | Attention |

Pan-cancer training supports:

```text
BRCA KIRC LUSC LUAD OV GBM LAML PRAD THCA HNSC
COAD LGG STAD LIHC SKCM BLCA CESC SARC ESCA PAAD
```

### Downstream survival analysis

Use [crossfit_multimodal_survival.py](scripts/crossfit_multimodal_survival.py)
for prediction with clinical variables and TMB. It fits seven fixed Cox
specifications on outer-training patients using inner-OOF FTPM features
and evaluates them on the corresponding outer-test patients. Training data
determine the design columns and risk threshold in each fold.

The two scripts below are **historical descriptive analyses**. Their second-stage
Cox models are fitted and scored on the same patients, so their results cannot
be reported as held-out predictive performance.

| Script | Cox models per cancer | Output |
|---|---:|---|
| `forest_CI_p_FTPM_TMB_clinic.py` | 3 | 48 forest plots, 16 KM plots, 3 CSV tables |
| `forest_KM_ROC_CI_p_FTPM_TMB_clinic.py` | 4 | 64 forest plots, 16 KM plots, 3 CSV tables |

Both scripts analyze 16 cancers:

```text
BRCA KIRC LUSC LUAD OV GBM LAML PRAD
THCA HNSC COAD LGG STAD LIHC SKCM BLCA
```

The three common Cox models are:

```text
baseline + TMB + FTPM
TMB + FTPM
FTPM only
```

The four-model script additionally fits:

```text
baseline + FTPM, without TMB
```

`FTPM` is the categorical High/Low group derived from the OOF risk score. The
historical second filename contains `ROC`, but that script does not calculate
ROC curves or AUC.

## Installation

Use a single CUDA GPU for real training. Install a PyTorch build appropriate
for your GPU and the Geneformer source and token dictionary matching the
checkpoint. The [test requirements](requirements-brca-v1.txt) cover the
shared Python dependencies. Geneformer and checkpoint files are separate.

```bash
python -m pip install -r requirements-brca-v1.txt
MPLBACKEND=Agg python -m unittest discover -s tests
```

The full grid requires 605 fits per cancer (5 × (40 × 3 + 1)). For 4096-token
models, check GPU memory before starting. Use a smaller grid such as
`--batch-sizes 2,4` if needed and record the grid before evaluation.

## Input data

### Training data

Gene-expression token files have no header. The training scripts transpose the
loaded matrix, so input columns correspond to samples and rows correspond to
token positions. Clinical files contain the event indicator, sample ID, and
survival time in days.

Use one specimen per patient. Duplicate TCGA participants cause an error.
Headerless clinical files use the following **one-based** columns.

| Format | ID | Event (1 = death) | Time (days) | Default for |
|---|---:|---:|---:|---|
| `brca2048` | 1 | 4 | 5 | BRCA 2048 |
| `standard` | 3 | 2 | 4 | BRCA 4096 and all pan-cancer scripts |

Choose `--clinical-format brca2048` for pan-cancer files with the V1 BRCA
layout. Verify expression column order with `--expr-sample-id-file` for a
single cancer or `--expr-sample-id-template 'data/TCGA-{cancer}/ids.txt'`
for multiple cancers. Without independent IDs only the sample count is checked.

Pan-cancer data are arranged as follows.

```text
data_root/
├── TCGA-BRCA/
│   ├── BRCA_expr_token_4096_without_colnames.txt
│   └── BRCA_sur_clinic_lnc_gene_without_colnames.txt
├── TCGA-LUAD/
│   └── ...
└── ...
```

### Forest/KM analysis data

```text
risk/TCGA-BRCA/OOF_risk.txt
risk/TCGA-BRCA/OOF_sample_ids.txt
tmb/TCGA-BRCA.tmb.csv
```

Requirements:

- `OOF_risk.txt`: one numeric risk score per row;
- `OOF_sample_ids.txt`: one matching sample ID per row, in the same order;
- clinical/TMB CSV columns: `Tumor_Sample_Barcode`, `time`, `event`,
  `age_group`, `gender`, and `TMB`;
- `time` is expected in months by the plotting scripts.

## Usage

Run commands from the repository root.

### Train BRCA V1 with nested CV

```bash
python scripts/run_brca_v1.py nested \
  --expr-file data/brca/tokens.txt --clinic-file data/brca/clinical.txt \
  --pretrained-model-dir checkpoints/geneformer-12L-30M --out results/brca-v1/nested
```

The six named scripts accept both the original underscore arguments and the
new hyphenated options. `--geneformer_batch_size` and `--freeze_layers` are
aliases for `--batch-sizes` and `--freeze-layers-grid`. A single value fixes
that parameter. The former CLcancer `--patience` and `--es_threshold` flags
are retired. Use `--epochs` to prespecify a training duration.

Use a fresh output directory per variant. The trainer checks code and input
signatures, so caches from the previous scripts cannot be resumed with this
version. Earlier scripts remain available in [commit 1488af2](https://github.com/JianYang-Lab/FTPM/tree/1488af2).
Pan-cancer runs put the files below
in `<out>/TCGA-<code>/`. Use `--resume` only for an identical signed run.
A failed cohort produces a nonzero exit status after remaining cohorts run.
Insufficient support for a tuning horizon raises an error. Unsupported
reporting horizons are recorded as missing.

Important outputs include the following files.

```text
nested_oof_predictions.csv             outer-test predictions only
outer_fold_metrics.csv                 reportable C-index and AUC by outer fold
nested_performance_summary.csv         mean, SD, and SE across outer folds
selected_hyperparameters.csv           selection provenance
survival_horizon_support.csv           cases/controls available at each horizon
outer_fold_*/tuning_results.csv        inner-CV tuning results
outer_fold_*/selected_inner_oof_predictions.csv
                                       second-stage Cox training features
outer_fold_*/outer_test_predictions.csv
                                       second-stage Cox test features
provenance.json                        machine-readable analysis declaration
run_config.json                        signed inputs, settings, checkpoint and code
```

Audit and conservatively clean a paired clinical/expression input before a
production rerun. The default does not remove short censored follow-up; that
filter is available only for a separately labelled sensitivity analysis:

```bash
python scripts/audit_clean_survival_pair.py \
  --clinical-format brca2048 \
  --clinic-file /path/to/BRCA_sur_clinic.txt \
  --expr-file /path/to/BRCA_expr_token_2048_without_colnames.txt \
  --out-dir results/revision/clinical_qc/BRCA_primary
```

Do not recompute a median on `nested_oof_predictions.csv`. The `risk_group`
column has already been assigned with the corresponding outer-training median.

### Train a 4096-token BRCA model

```bash
python scripts/FTPM_4096_brca.py \
  --expr_file /path/to/BRCA_expr_token_4096_without_colnames.txt \
  --clinic_file /path/to/BRCA_sur_clinic.txt \
  --pretrained_model_dir /path/to/geneformer \
  --out results/brca
```

### Train selected pan-cancer models

```bash
python scripts/FTPM_cancer_4096_pan-caner.py \
  --data_root /path/to/data_root \
  --pretrained_model_dir /path/to/geneformer \
  --out results/pan_cancer \
  --cancer_types BRCA,LUAD,KIRC
```

### Cross-fit seven multimodal Cox models

Use the nested outputs from the previous pan-cancer command. The metadata
must contain the same patient IDs and event status. The time unit below
applies to the clinical/TMB CSV. Set it to match the actual file.

```bash
python scripts/crossfit_multimodal_survival.py \
  --nested-template 'results/pan_cancer/TCGA-{cancer}' \
  --meta-template 'tmb/TCGA-{cancer}.tmb.csv' --time-unit months \
  --cancers BRCA,LUAD,KIRC --out results/multimodal
```

Inspect `tables/Table_S10_outer_fold_metrics.csv` for failed fits and
complete-case counts. Summaries and pooled KM plots require successful
fits in every outer fold for each model and cancer. Keep the original
fold files, including inner-OOF predictions. A plot-only archive is insufficient.

### Historical three-model forest/KM analysis

```bash
python scripts/forest_CI_p_FTPM_TMB_clinic.py \
  --score-template 'risk/TCGA-{cancer}/OOF_risk.txt' \
  --sid-template 'risk/TCGA-{cancer}/OOF_sample_ids.txt' \
  --meta-template 'tmb/{cancer}.tmb.csv' \
  --fig-dir 'results/forest_ci/forest' \
  --km-dir 'results/forest_ci/km' \
  --tbl-dir 'results/forest_ci/tables'
```

### Historical four-model forest/KM analysis

```bash
python scripts/forest_KM_ROC_CI_p_FTPM_TMB_clinic.py \
  --score-template 'risk/TCGA-{cancer}/OOF_risk.txt' \
  --sid-template 'risk/TCGA-{cancer}/OOF_sample_ids.txt' \
  --meta-template 'tmb/{cancer}.tmb.csv' \
  --fig-dir 'results/forest_km/forest' \
  --km-dir 'results/forest_km/km' \
  --tbl-dir 'results/forest_km/tables'
```

Use different output directories because the two analysis scripts share some
output filenames.

The CSV tables are:

```text
table1.CI_p_FTPM.csv
table1.CI_p_TMB_FTPM.csv
table1.CI_p_baseline_TMB_FTPM.csv
```

## MCP server

Install and register the MCP server:

```bash
cd ftpm_vibe
pip install -e .
claude mcp add ftmp -- python -m ftmp_mcp
```

Main MCP tools:

| Tool | Purpose |
|---|---|
| `check_ftmp_installation` | Check Python, GPU, dependencies, and scripts |
| `run_ftmp_cox_2048_brca` | Train the 2048-token BRCA model |
| `run_ftmp_cox_4096_brca` | Train the 4096-token BRCA model |
| `run_ftmp_cox_2048_pan_cancer` | Train 2048-token pan-cancer models |
| `run_ftmp_cox_4096_pan_cancer` | Train 4096-token pan-cancer models |
| `run_ftmp_cox_cancer_4096_brca` | Train BRCA with CLcancer |
| `run_ftmp_cox_cancer_4096_pan_cancer` | Train pan-cancer models with CLcancer |
| `run_ftmp_forest_ci_analysis` | Run the three-model downstream analysis |
| `run_ftmp_forest_km_clinic_analysis` | Run the four-model downstream analysis |
| `search_ftmp_docs` | Search this README |

Existing `ftmp_*` package and tool names are retained for backward
compatibility.

## Results

Always report OOF metrics as model performance. Metrics calculated from a final
model evaluated on its own training data are apparent performance and may be
optimistic.

## Citation

If you use FTPM, please cite the associated publication when available.

## License

MIT
