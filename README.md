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

## BRCA V1 workflow

Start with the [V1 training and evaluation guide](docs/BRCA_V1.md).
The [V1 entry point](scripts/run_brca_v1.py) runs the 2,048-token mean-pooling
Cox model. Use `nested` for five-fold held-out evaluation and `refit` for
the fixed BS8/L3 model for external prediction. The older standalone training
commands below follow different validation protocols.

The project provides:

- Geneformer Cox models for single-cancer and pan-cancer analysis;
- 2048-token and 4096-token model variants;
- five-fold out-of-fold (OOF) risk prediction;
- forest plots, Kaplan-Meier plots, and C-index summaries combining FTPM risk,
  clinical variables, and tumor mutational burden (TMB);
- an MCP server for running the workflows with an AI assistant.

## Scripts

### Model training

| Script | Scope | Tokens | Pooling |
|---|---|---:|---|
| `FTPM_2048_brca.py` | BRCA | 2048 | Mean |
| `FTPM_4096_brca.py` | BRCA | 4096 | Attention |
| `FTPM_2048_pan-caner.py` | Pan-cancer | 2048 | Mean |
| `FTPM_4096_pan-caner.py` | Pan-cancer | 4096 | Attention |
| `FTPM_cancer_4096_brca.py` | BRCA with early stopping | 4096 | Attention |
| `FTPM_cancer_4096_pan-caner.py` | Pan-cancer with early stopping | 4096 | Attention |

Pan-cancer training supports:

```text
BRCA KIRC LUSC LUAD OV GBM LAML PRAD THCA HNSC
COAD LGG STAD LIHC SKCM BLCA CESC SARC ESCA PAAD
```

### Downstream survival analysis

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

Training requires a CUDA GPU. The 2048-token models typically require at least
40 GB VRAM, while the 4096-token models typically require at least 80 GB.

```bash
pip install torch transformers datasets scikit-learn scikit-survival geneformer
pip install numpy pandas scipy lifelines matplotlib
```

## Input data

### Training data

Gene-expression token files have no header. The training scripts transpose the
loaded matrix, so input columns correspond to samples and rows correspond to
token positions. Clinical files contain the event indicator, sample ID, and
survival time in days.

Pan-cancer data are arranged as:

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

### Run the three-model forest/KM analysis

```bash
python scripts/forest_CI_p_FTPM_TMB_clinic.py \
  --score-template 'risk/TCGA-{cancer}/OOF_risk.txt' \
  --sid-template 'risk/TCGA-{cancer}/OOF_sample_ids.txt' \
  --meta-template 'tmb/{cancer}.tmb.csv' \
  --fig-dir 'results/forest_ci/forest' \
  --km-dir 'results/forest_ci/km' \
  --tbl-dir 'results/forest_ci/tables'
```

### Run the four-model forest/KM analysis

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
| `run_ftmp_cox_cancer_4096_brca` | Train BRCA with early stopping |
| `run_ftmp_cox_cancer_4096_pan_cancer` | Train pan-cancer models with early stopping |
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
